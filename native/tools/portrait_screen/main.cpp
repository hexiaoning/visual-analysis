#include "align_model_views.h"
#include "grid_fusion.h"
#include "observed_detail.h"
#include "screen_contours.h"
#include "screen_restore.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

fs::path path(const json& value) {
    const auto& name = value.get_ref<const json::string_t&>();
    return fs::path(std::u8string(name.begin(), name.end()));
}

cv::Mat load(const json& name) {
    std::ifstream file(path(name), std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open a source image");
    }
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), {});
    cv::Mat data = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (data.empty()) {
        throw std::runtime_error("Could not decode a source image");
    }
    return data;
}

void writeImage(const fs::path& location, const cv::Mat& pixels) {
    std::vector<unsigned char> encoded;
    if (!cv::imencode(".png", pixels, encoded)) {
        throw std::runtime_error("Could not encode a portrait");
    }
    std::ofstream stream(location, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(encoded.data()), encoded.size());
    if (!stream) {
        throw std::runtime_error("Could not save a portrait");
    }
}

cv::Matx23d transform(const json& input) {
    cv::Matx23d affine;
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 3; ++x) {
            affine(y, x) = input.at(y).at(x).get<double>();
        }
    }
    if (!cv::checkRange(cv::Mat(affine))) {
        throw std::invalid_argument("Invalid source-to-crop transform");
    }
    return affine;
}

cv::Matx23d captureTransform(const json& row) {
    auto affine = transform(row.at("nativeToAligned"));
    const auto origin = row.find("nativeCropOrigin");
    if (origin == row.end()) {
        return affine;
    }
    if (!origin->is_array() || origin->size() != 2 ||
        !origin->at(0).is_number_integer() || !origin->at(1).is_number_integer()) {
        throw std::invalid_argument("Expected two pixel coordinates in nativeCropOrigin");
    }
    const double x = origin->at(0).get<double>();
    const double y = origin->at(1).get<double>();
    const double bound = std::numeric_limits<int>::max();
    if (x < 0. || y < 0. || x > bound || y > bound) {
        throw std::invalid_argument("Invalid nativeCropOrigin coordinates");
    }
    const auto offset = affine * cv::Vec3d(x, y, 1.);
    affine(0, 2) = offset[0];
    affine(1, 2) = offset[1];
    if (!cv::checkRange(cv::Mat(affine))) {
        throw std::invalid_argument("Invalid source-to-crop transform");
    }
    return affine;
}

cv::Size size(const json& input) {
    const auto w = input.at(0).get<int>();
    const auto h = input.at(1).get<int>();
    if (w < 1 || h < 1) {
        throw std::invalid_argument("Invalid source raster size");
    }
    return {w, h};
}

cv::Mat featheredDifference(const cv::Mat& source, const cv::Mat& cleaned) {
    cv::Mat raw, processed;
    source.convertTo(raw, CV_32F);
    cleaned.convertTo(processed, CV_32F);
    cv::Mat delta = processed - raw;
    const float width = std::min(source.rows, source.cols) * (17.f / 256.f);
    for (int y = 0; y < delta.rows; ++y) {
        auto* row = delta.ptr<cv::Vec3f>(y);
        for (int x = 0; x < delta.cols; ++x) {
            const int edge = std::min({x, y, delta.cols - 1 - x, delta.rows - 1 - y});
            row[x] *= std::clamp(edge / width, 0.f, 1.f);
        }
    }
    return delta;
}

cv::Mat alignedPhase(const cv::Mat& native, const cv::Mat& cleaned, const cv::Mat& raw,
                     const json& transport, const cv::Matx23d& affine) {
    cv::Mat phase;
    const auto mode = transport.at("mode").get<std::string>();
    if (mode == "direct") {
        cv::warpAffine(cleaned, phase, affine, raw.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        return phase;
    }
    const cv::Mat sourceDelta = featheredDifference(native, cleaned);
    cv::Mat delta;
    if (mode == "delta") {
        cv::warpAffine(sourceDelta, delta, transform(transport.at("matrix")), raw.size(), cv::INTER_CUBIC);
    } else if (mode == "reduced") {
        cv::Mat full, reduced, sized;
        cv::warpAffine(sourceDelta, full, transform(transport.at("withinSource")), size(transport.at("full")),
                       cv::INTER_NEAREST);
        cv::resize(full, reduced, size(transport.at("reduced")), 0., 0., cv::INTER_AREA);
        cv::resize(reduced, sized, size(transport.at("resized")), 0., 0., cv::INTER_AREA);
        cv::warpAffine(sized, delta, transform(transport.at("matrix")), raw.size(),
                       cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    } else {
        throw std::invalid_argument("Invalid phase transport method");
    }
    cv::Mat aligned;
    raw.convertTo(aligned, CV_32F);
    aligned += delta;
    aligned.convertTo(phase, CV_8UC3);
    return phase;
}

json frequencies(const std::vector<cv::Point2f>& values) {
    json result = json::array();
    for (auto p : values) {
        result.push_back({p.x, p.y});
    }
    return result;
}

void validateSample(const std::string& key) {
    if (key.empty() || key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
        std::string::npos) {
        throw std::invalid_argument("Invalid screen sample identifier");
    }
}

json run(const json& rows, const fs::path& output, bool writeNarrow, bool writeFineCorrection, bool writeScaleCorrection) {
    json audit = json::object();
    for (auto entry = rows.begin(); entry != rows.end(); ++entry) {
        const auto& key = entry.key();
        validateSample(key);
        const auto& data = entry.value();
        const auto native = load(data.at("native"));
        const auto raw = load(data.at("alignedRaw"));
        const auto base = load(data.at("previous"));
        const auto affine = transform(data.at("nativeToAligned"));
        const auto start = Clock::now();
        const auto peaks = visual::screen::detect(native);
        const auto detected = Clock::now();
        const auto cleaned = visual::screen::averagePeriods(native, peaks);
        const auto phase = peaks.periods.empty() ? raw.clone()
            : alignedPhase(native, cleaned, raw, data.at("transport"), affine);
        const auto sampled = Clock::now();
        const auto result = visual::screen::selectBase(raw, base, phase, peaks, affine);
        const auto stop = Clock::now();
        const auto ms = [](auto t) { return std::chrono::duration<double, std::milli>(t).count(); };
        const auto out = output / key;
        fs::create_directories(out);
        writeImage(out / L"phase.png", phase);
        writeImage(out / L"selected.png", result.usePhase ? phase : base);
        audit[key] = {{"chosen", result.usePhase ? "phase" : "previous"}, {"frequencies", frequencies(peaks.frequencies)},
                      {"periods", frequencies(peaks.periods)}, {"carrierRatio", result.carrierRatio},
                      {"midbandRatio", result.midbandRatio}, {"baseCoarseError", result.baseCoarseError},
                      {"phaseCoarseError", result.phaseCoarseError}, {"detectMs", ms(detected - start)},
                      {"sampleMs", ms(sampled - detected)}, {"selectMs", ms(stop - sampled)}};
        if (writeNarrow) {
            const auto begin = Clock::now();
            const auto narrow = peaks.periods.empty() ? raw.clone() : alignedPhase(
                native, visual::screen::subtractCoherentCarrier(native, peaks), raw, data.at("transport"), affine);
            audit[key]["subtractMs"] = ms(Clock::now() - begin);
            writeImage(out / L"narrow.png", narrow);
        }
        if (writeFineCorrection || writeScaleCorrection) {
            const auto begin = Clock::now();
            const auto fine = visual::screen::retainLowFrequencies(raw, phase);
            audit[key]["fineCorrectionMs"] = ms(Clock::now() - begin);
            audit[key]["fineCorrectionDevice"] = fine.usedOpenCl ? "opencl-gpu" : "cpu";
            if (writeFineCorrection) {
                writeImage(out / L"fine-correction.png", fine.image);
            }
            if (writeScaleCorrection) {
                const auto scaleBegin = Clock::now();
                const auto scales = visual::screen::emphasizeLuminanceScales(fine.image);
                cv::Mat mild;
                cv::addWeighted(fine.image, .75, scales.moderate, .25, 0., mild);
                audit[key]["scaleCorrectionMs"] = ms(Clock::now() - scaleBegin);
                audit[key]["scaleCorrectionDevice"] = scales.usedOpenCl ? "opencl-gpu" : "cpu";
                writeImage(out / L"scale-mild.png", mild);
                writeImage(out / L"scale-moderate.png", scales.moderate);
                writeImage(out / L"scale-broad.png", scales.broad);
            }
        }
        std::cout << key << ": " << (result.usePhase ? "phase" : "previous") << '\n';
    }
    return audit;
}

json runCaptureReplay(const json& rows, const fs::path& output, bool guardCaptureDetail, bool balanceDetail,
                      bool reportFeatureReplay) {
    json audit = json::object();
    for (const auto& [key, data] : rows.items()) {
        validateSample(key);
        const auto& candidates = data.at("candidates");
        const auto prior = data.at("previous").get<std::vector<std::string>>();
        if (!candidates.is_object() || prior.empty() || prior.size() > 2 ||
            (prior.size() == 2 && prior[0] == prior[1])) {
            throw std::invalid_argument("Expected named crops and one or two distinct previously displayed candidates");
        }
        auto names = prior;
        for (const auto& [name, image] : candidates.items()) {
            if (std::find(prior.begin(), prior.end(), name) == prior.end()) {
                names.push_back(name);
            }
        }
        std::optional<std::size_t> contourAlternative;
        if (const auto alternative = data.find("contourAlternative"); alternative != data.end()) {
            const auto name = alternative->get<std::string>();
            if (!guardCaptureDetail || !candidates.contains(name)) {
                throw std::invalid_argument("contourAlternative requires guardCaptureDetail and a named crop");
            }
            contourAlternative = static_cast<std::size_t>(std::find(names.begin(), names.end(), name) - names.begin());
        }
        std::vector<cv::Mat> crops;
        crops.reserve(names.size());
        for (const auto& name : names) {
            crops.push_back(load(candidates.at(name)));
        }
        const auto native = load(data.at("native"));
        const auto affine = captureTransform(data);
        auto result = visual::screen::rankAtCaptureResolution(native, affine, crops, prior.size() == 2,
                                                               guardCaptureDetail, contourAlternative);
        const auto out = output / key;
        fs::create_directories(out);
        json balanced = json::object();
        if (balanceDetail && prior.size() == 1) {
            for (auto& option : visual::screen::balanceCaptureDetail(native, affine, crops, result)) {
                const auto name = names[option.source] + "-protected";
                if (candidates.contains(name)) {
                    throw std::invalid_argument("A balanced candidate conflicts with an existing name");
                }
                const auto filename = "balanced-" + std::to_string(option.source) + ".png";
                writeImage(out / filename, option.image);
                balanced[name] = filename;
                names.push_back(name);
                crops.push_back(std::move(option.image));
            }
            if (!balanced.empty()) {
                result = visual::screen::rankAtCaptureResolution(native, affine, crops, false,
                                                                 guardCaptureDetail, contourAlternative);
            }
        }
        writeImage(out / L"selected.png", crops[result.selected]);
        if (prior.size() == 2) {
            writeImage(out / L"selected-2.png", crops[1]);
        }
        json scores = json::object();
        for (std::size_t i = 0; i < names.size(); ++i) {
            scores[names[i]] = {{"error", result.scores[i].error}, {"detailRatio", result.scores[i].relativeDetail}};
            if (reportFeatureReplay) {
                auto errors = json::array();
                for (const auto error : result.scores[i].featureErrors) {
                    errors.push_back(error ? json(*error) : json(nullptr));
                }
                scores[names[i]]["featureErrors"] = std::move(errors);
            }
        }
        const auto selected = prior.size() == 2 ? prior : std::vector<std::string>{names[result.selected]};
        audit[key] = {{"selected", selected}, {"blur", result.blur}, {"scores", scores}};
        if (guardCaptureDetail) {
            audit[key]["chromaBandRms"] = result.chromaBandRms ? json(*result.chromaBandRms) : json(nullptr);
            audit[key]["squareCarrier"] = result.squareCarrier;
        }
        if (contourAlternative) {
            audit[key]["contourAlternativeUsed"] = result.contourAlternativeUsed;
        }
        if (balanceDetail) {
            audit[key]["detailBalanced"] = balanced;
        }
    }
    return audit;
}

template<class Json>
const Json& samples(const Json& config) {
    const auto& rows = config.at("rows");
    if (!rows.is_object() || rows.empty()) {
        throw std::invalid_argument("The manifest must contain at least one named sample");
    }
    return rows;
}

json runModelViewAlignment(const json& rows, const fs::path& output) {
    const auto offsetJson = [](const std::optional<cv::Point2f>& offset) {
        return offset ? json::array({offset->x, offset->y}) : json(nullptr);
    };
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto& items = row.at("views");
        if (!items.is_array() || items.size() != 3) {
            throw std::invalid_argument("Expected three aligned model-output paths");
        }
        const std::array<cv::Mat, 3> views{load(items.at(0)), load(items.at(1)), load(items.at(2))};
        const auto result = visual::screen::alignModelViews(load(row.at("observed")), load(row.at("anchor")), views);
        const auto directory = output / ("case-" + key);
        if (!fs::create_directory(directory)) {
            throw std::invalid_argument("Duplicate sample name");
        }
        writeImage(directory / L"median.png", result.original);
        writeImage(directory / L"warp-whole.png", result.whole);
        writeImage(directory / L"align-then-median.png", result.aligned);
        json viewsOffset = json::array();
        for (const auto& position : result.viewOffsets) {
            viewsOffset.push_back(offsetJson(position));
        }
        results[key] = {{"whole", offsetJson(result.wholeOffset)}, {"views", viewsOffset}};
    }
    return results;
}

json runGeneratedDetailMix(const json& rows, const fs::path& output, std::string_view method) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto anchor = load(row.at("anchor"));
        const auto generated = load(row.at("generated"));
        const auto filename = "mixed-" + key + ".png";
        if (method == "coherent-contours") {
            const auto observation = row.contains("observed") ? load(row.at("observed")) : anchor;
            const auto began = Clock::now();
            const auto mixed = visual::screen::transferCoherentContours(anchor, observation, generated);
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - began).count();
            writeImage(output / filename, mixed.image);
            results[key] = {{"image", filename}, {"device", mixed.usedOpenCl ? "opencl-gpu" : "cpu"}, {"transferMs", ms}};
        } else {
            const auto mixed = method == "band-transfer" ? visual::screen::transferLuminanceBands(anchor, generated)
                                                         : visual::screen::mixGeneratedDetail(anchor, generated);
            writeImage(output / filename, mixed);
            results[key] = filename;
        }
    }
    return results;
}

json runCaptureToneGuard(const nlohmann::ordered_json& rows, const fs::path& output, double gap) {
    json choices = json::object();
    for (auto row = rows.begin(); row != rows.end(); ++row) {
        const auto& key = row.key();
        if (key.empty() || key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
                != std::string::npos) {
            throw std::invalid_argument("Invalid sample name");
        }
        const auto destination = output / ("selected-" + key + ".png");
        if (fs::exists(destination)) {
            throw std::invalid_argument("Duplicate output filename");
        }
        const auto previous = row.value().at("previous").get<std::vector<std::string>>();
        if (previous.empty() || previous.size() > 2) {
            throw std::invalid_argument("Expected one or two previous candidates");
        }
        const auto& catalog = row.value().at("candidates");
        const auto observed = load(row.value().at("observed").get<std::string>());
        const auto baseline = load(catalog.at(previous.front()).get<std::string>());
        std::vector<std::string> names;
        std::vector<cv::Mat> alternatives;
        for (auto option = catalog.begin(); option != catalog.end(); ++option) {
            if (std::find(previous.begin(), previous.end(), option.key()) == previous.end()) {
                if (option.key() == "tone-only") {
                    throw std::invalid_argument("The tone-only name is reserved for an adjustment");
                }
                names.push_back(option.key());
                alternatives.push_back(load(option.value().get<std::string>()));
            }
        }
        const auto choice = visual::screen::chooseCaptureTone(observed, baseline, alternatives, gap);
        auto name = previous.front();
        if (choice.alternative) {
            name = names[*choice.alternative];
        } else if (choice.adjustedTone) {
            name = "tone-only";
        }
        writeImage(destination, choice.image);
        choices[key] = name;
    }
    return choices;
}

json runContourProjection(const json& rows, const fs::path& output, bool writeProjectionSteps) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto observed = load(row.at("observed")), guide = load(row.at("guide")), donor = load(row.at("donor"));
        const auto start = Clock::now();
        const auto result = visual::screen::projectScreenContours(observed, guide, donor, writeProjectionSteps);
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto out = output / key;
        fs::create_directory(out);
        writeImage(out / L"guided.png", result.guided);
        writeImage(out / L"projected.png", result.projected);
        for (std::size_t i = 0; i < result.intermediate.size(); ++i) {
            if (!result.intermediate[i].empty()) {
                writeImage(out / ("projected-step-" + std::to_string(i + 1) + ".png"), result.intermediate[i]);
            }
        }
        auto cameras = json::array();
        if (result.cameras) {
            for (const auto& fit : *result.cameras)
                cameras.push_back({fit.sigma, fit.x, fit.y});
        }
        results[key] = {{"cameras", cameras}, {"projectionMs", elapsed}};
    }
    return results;
}

json runDetailProjection(const json& rows, const fs::path& output) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto anchor = load(row.at("anchor")), candidate = load(row.at("candidate"));
        const auto start = Clock::now();
        const auto result = visual::screen::projectCaptureDetail(anchor, candidate);
        const double workMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto record = [&](std::string_view kind, const std::optional<visual::screen::BoundedCaptureDetail>& variant) {
            if (!variant)
                return json(nullptr);
            const auto filename = key + "-" + std::string(kind) + ".png";
            writeImage(output / filename, variant->image);
            return json{{"image", filename}, {"strength", variant->strength}, {"detailRatio", variant->relativeDetail}};
        };
        results[key] = {{"originalDetailRatio", result.originalRatio}, {"projectionMs", workMs},
                        {"device", "cpu"},
                        {"background", record("background", result.background)}, {"linear", record("linear", result.linear)}};
    }
    return results;
}

json runContourEvidence(const json& rows) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto& options = row.at("candidates");
        if (!options.is_object() || options.empty())
            throw std::invalid_argument("Expected a named set of contour candidates");
        std::vector<std::string> names;
        std::vector<cv::Mat> images;
        for (const auto& [name, file] : options.items()) {
            validateSample(name);
            names.push_back(name);
            images.push_back(load(file));
        }
        const auto guide = load(row.at("guide"));
        const auto start = Clock::now();
        const auto findings = visual::screen::scoreScreenContours(guide, images);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        json scores = json::object();
        for (std::size_t i = 0; i < names.size(); ++i)
            scores[names[i]] = {{"parts", findings[i].parts}, {"weakest", findings[i].weakest}};
        results[key] = {{"scores", scores}, {"scoreMs", ms}};
    }
    return results;
}

json runObservedEdgeBoost(const json& rows, const fs::path& output, bool preferOpenCl) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto guide = load(row.at("guide")), candidate = load(row.at("candidate"));
        const double strength = row.value("strength", .45);
        std::optional<unsigned> mask;
        if (const auto value = row.find("partMask"); value != row.end()) {
            if (!value->is_number_integer() || *value < 0 || *value > 15)
                throw std::invalid_argument("partMask must be an integer in [0, 15]");
            mask = value->get<unsigned>();
        }
        const auto start = Clock::now();
        const auto result = visual::screen::boostObservedPortraitEdges(guide, candidate, strength, preferOpenCl, mask);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto filename = key + "-boosted.png";
        writeImage(output / filename, result.image);
        results[key] = {{"image", filename}, {"strength", strength}, {"boostMs", ms},
                        {"device", result.usedOpenCl ? cv::ocl::Device::getDefault().name() : "cpu"}};
        if (mask)
            results[key]["partMask"] = *mask;
    }
    return results;
}

json runScreenVeilCorrection(const json& rows, const fs::path& output, bool preferOpenCl) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto image = load(row.at("candidate"));
        const double strength = row.value("strength", .82);
        const bool neutral = row.value("neutral", true);
        const auto start = Clock::now();
        const auto result = visual::screen::correctScreenVeil(image, strength, neutral, preferOpenCl);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto filename = key + "-veil.png";
        writeImage(output / filename, result.image);
        results[key] = {{"image", filename}, {"strength", strength}, {"neutral", neutral}, {"correctionMs", ms},
                        {"centerBgr", {result.center[0], result.center[1], result.center[2]}},
                        {"device", result.usedOpenCl ? cv::ocl::Device::getDefault().name() : "cpu"}};
    }
    return results;
}

json runVeilRefinement(const json& rows, const fs::path& output, bool preferOpenCl) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto native = load(row.at("native")), guide = load(row.at("guide")), previous = load(row.at("previous"));
        const auto affine = captureTransform(row);
        const auto start = Clock::now();
        const auto result = visual::screen::refineVeilRepresentative(native, affine, guide, previous, preferOpenCl);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto filename = key + "-representative.png";
        writeImage(output / filename, result.image);
        json replacement = nullptr;
        if (result.restoredPart) {
            replacement = {{"tone", result.tone}, {"restoredPart", *result.restoredPart},
                           {"replayRatio", result.replayRatio}, {"detailRatio", result.detailRatio}};
        }
        results[key] = {{"image", filename}, {"replacement", replacement}, {"refinementMs", ms},
                        {"boostDevice", result.usedOpenCl ? cv::ocl::Device::getDefault().name() : "cpu"}};
    }
    return results;
}

json runObservedDetail(const json& rows, const fs::path& output, bool preferOpenCl) {
    json results = json::object();
    for (const auto& [key, row] : rows.items()) {
        validateSample(key);
        const auto raw = load(row.at("alignedRaw"));
        const auto start = Clock::now();
        const auto result = visual::screen::observedDetail(raw, preferOpenCl);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto filename = key + "-observed.png";
        writeImage(output / filename, result.image);
        results[key] = {{"image", filename}, {"route", std::string(result.route)}, {"computeMs", ms},
                        {"scaleDevice", result.usedOpenCl ? cv::ocl::Device::getDefault().name() : "cpu"}};
    }
    return results;
}

void createOutput(const fs::path& output) {
    if (!output.parent_path().empty()) {
        fs::create_directories(output.parent_path());
    }
    if (!fs::create_directory(output)) {
        throw std::runtime_error("Choose a new output directory for this run");
    }
}

}

int wmain(int argc, wchar_t** argv) {
    try {
        const std::wstring_view mode = argc == 4 ? argv[1] : L"";
        const bool tone = mode == L"--capture-tone-guard";
        const bool grid = mode == L"--grid-fusion";
        const bool alignViews = mode == L"--align-model-views";
        const bool mixDetails = mode == L"--mix-generated-detail";
        const bool projectContours = mode == L"--project-screen-contours";
        const bool boundDetail = mode == L"--project-capture-detail";
        const bool scoreContours = mode == L"--score-screen-contours";
        const bool boostEdges = mode == L"--boost-observed-edges";
        const bool correctVeil = mode == L"--correct-screen-veil";
        const bool refineVeil = mode == L"--refine-veil-representative";
        const bool observed = mode == L"--observed-detail";
        const bool namedMode = observed || tone || grid || alignViews || mixDetails || projectContours || boundDetail ||
            scoreContours || boostEdges || correctVeil || refineVeil;
        if (argc != 3 && !namedMode) {
            throw std::invalid_argument(
                "Usage: PortraitScreen.exe [--capture-tone-guard | --grid-fusion | --align-model-views | "
                "--mix-generated-detail | --project-screen-contours | --project-capture-detail | --score-screen-contours | "
                "--observed-detail | --boost-observed-edges | --correct-screen-veil | --refine-veil-representative] "
                "manifest.json output-directory");
        }
        const int firstPath = namedMode ? 2 : 1;
        std::ifstream manifest(fs::path(argv[firstPath]), std::ios::binary);
        if (!manifest) {
            throw std::runtime_error("Cannot open the manifest");
        }
        const fs::path output(argv[firstPath + 1]);
        cv::setNumThreads(1);
        json results;
        if (observed) {
            const auto config = json::parse(manifest);
            const auto& rows = samples(config);
            createOutput(output);
            results = runObservedDetail(rows, output, config.value("preferOpenCl", false));
        } else if (grid) {
            results = {{"samples", visual::screen::runGridFusion(manifest, output)}};
        } else if (alignViews || mixDetails) {
            const auto config = json::parse(manifest);
            const auto& rows = samples(config);
            const auto method = mixDetails ? config.value("method", std::string("generated-detail")) : "";
            if (mixDetails && method != "generated-detail" && method != "band-transfer" && method != "coherent-contours") {
                throw std::invalid_argument("Unknown detail mix method");
            }
            createOutput(output);
            results = alignViews ? runModelViewAlignment(rows, output)
                                 : runGeneratedDetailMix(rows, output, method);
        } else if (projectContours || boundDetail || scoreContours || boostEdges || correctVeil || refineVeil) {
            const auto config = json::parse(manifest);
            const auto& rows = samples(config);
            createOutput(output);
            if (scoreContours)
                results = runContourEvidence(rows);
            else if (boundDetail)
                results = runDetailProjection(rows, output);
            else if (boostEdges)
                results = runObservedEdgeBoost(rows, output, config.value("preferOpenCl", true));
            else if (correctVeil)
                results = runScreenVeilCorrection(rows, output, config.value("preferOpenCl", false));
            else if (refineVeil)
                results = runVeilRefinement(rows, output, config.value("preferOpenCl", false));
            else
                results = runContourProjection(rows, output, config.value("writeProjectionSteps", false));
        } else if (tone) {
            const auto config = nlohmann::ordered_json::parse(manifest);
            const auto& rows = samples(config);
            const auto gap = config.value("gap", 21.);
            createOutput(output);
            results = runCaptureToneGuard(rows, output, gap);
        } else {
            const auto config = json::parse(manifest);
            const auto& rows = samples(config);
            const auto writeNarrow = config.value("writeNarrow", false);
            const auto writeFineCorrection = config.value("writeFineCorrection", false);
            const auto writeScaleCorrection = config.value("writeScaleCorrection", false);
            const auto replay = config.value("rankAtCaptureResolution", false);
            const auto guard = replay && config.value("guardCaptureDetail", false);
            const auto balance = config.value("balanceCaptureDetail", false);
            const auto featureReport = replay && config.value("reportFeatureReplay", false);
            if (balance && !guard) {
                throw std::invalid_argument("balanceCaptureDetail requires rankAtCaptureResolution and guardCaptureDetail");
            }
            createOutput(output);
            results = replay ? runCaptureReplay(rows, output, guard, balance, featureReport)
                             : run(rows, output, writeNarrow, writeFineCorrection, writeScaleCorrection);
        }
        const auto pending = output / L"results.pending.json";
        std::ofstream report(pending, std::ios::binary);
        report << results.dump(2) << '\n';
        report.close();
        if (!report) {
            throw std::runtime_error("Could not save the report");
        }
        fs::rename(pending, output / L"results.json");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
