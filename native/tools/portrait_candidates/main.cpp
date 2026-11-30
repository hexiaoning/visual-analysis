#include "portrait_selection.h"
#include "appearance_cover.h"
#include "box_motion.h"
#include "motion_defocus.h"
#include "band_motion.h"
#include "discrete_exposure.h"
#include "exposure_normalizer.h"
#include "exposure_recombination.h"
#include "fine_band_limit.h"
#include "geometry_calibration.h"
#include "guided_detail.h"
#include "learned_exposure.h"
#include "opponent_geometry.h"
#include "phase_detail.h"
#include "regional_detail.h"
#include "short_exposure.h"
#include "source_evidence.h"
#include "two_tap_cover.h"
#include "two_tap_search.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <windows.h>

namespace fs = std::filesystem;
using portrait_selection::Result;
using portrait_selection::Route;

namespace {
cv::Mat read_image(const fs::path &input, int mode = cv::IMREAD_COLOR) {
    std::ifstream stream(input, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Cannot open input image");
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(stream)), {});
    const auto image = cv::imdecode(bytes, mode);
    if (image.empty())
        throw std::runtime_error("Failed to decode input image");
    return image;
}

void write_image(const fs::path &output, const cv::Mat &image) {
    std::vector<unsigned char> bytes;
    if (!cv::imencode(".png", image, bytes))
        throw std::runtime_error("PNG encoding failed");
    std::ofstream stream(output, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    stream.close();
    if (!stream)
        throw std::runtime_error("Failed to save candidate PNG");
}

void publish_new_image(const fs::path &output, const cv::Mat &image) {
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path pending = output;
    pending += ".tmp-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(timestamp);
    try {
        write_image(pending, image);
        if (!MoveFileExW(pending.c_str(), output.c_str(), 0))
            throw std::runtime_error("Could not publish output as a new file");
    } catch (...) {
        std::error_code ignored;
        fs::remove(pending, ignored);
        throw;
    }
}

cv::Mat combine_detail_consensus(const std::array<cv::Mat, 3> &candidates) {
    for (const auto &image : candidates)
        if (image.size() != cv::Size(512, 512) || image.type() != CV_8UC3)
            throw std::invalid_argument("Expected three aligned 512x512 BGR portraits");
    // Clamp the third value to the range of the first two to obtain the median.
    cv::Mat lower, upper, result;
    cv::min(candidates[0], candidates[1], lower);
    cv::max(candidates[0], candidates[1], upper);
    cv::max(candidates[2], lower, result);
    cv::min(result, upper, result);
    return result;
}

const char *route_name(Route name) { return name == Route::codeformer ? "codeformer" : "amd"; }

using Json = nlohmann::ordered_json;

using DonorWeights = std::array<std::array<float, 3>, 4>;

DonorWeights read_donor_weights(const fs::path &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Cannot open local donor weights");
    const auto model = Json::parse(stream);
    const auto &weights = model.at("weights");
    DonorWeights result{};
    if (model.at("schema") != "portrait-local-donors-v1" || !weights.is_array() || weights.size() != result.size())
        throw std::invalid_argument("Expected four facial regions in a version 1 local donor profile");
    for (size_t region = 0; region < result.size(); ++region) {
        const auto &row = weights.at(region);
        if (!row.is_array() || row.size() != result[region].size())
            throw std::invalid_argument("Expected three donor weights per facial region");
        double total = 0.0;
        for (size_t donor = 0; donor < result[region].size(); ++donor) {
            if (!row[donor].is_number())
                throw std::invalid_argument("Donor weights must be finite numbers");
            const double weight = row[donor].get<double>();
            if (!std::isfinite(weight) || weight < 0.0 || weight > 1.0)
                throw std::invalid_argument("Donor weights must be between zero and one");
            result[region][donor] = static_cast<float>(weight);
            total += weight;
        }
        if (total > 1.0 + 1e-7)
            throw std::invalid_argument("Donor weights cannot sum above one within a facial region");
    }
    return result;
}

cv::Mat compose_local_donors(const cv::Mat &base, const std::array<cv::Mat, 3> &donors, const DonorWeights &weights) {
    const auto check = [](const cv::Mat &image) {
        if (image.size() != cv::Size(512, 512) || image.type() != CV_8UC3)
            throw std::invalid_argument("Local donor mixing requires aligned 512x512 BGR images");
    };
    check(base);
    for (const auto &donor : donors)
        check(donor);
    struct FacialWindow { float x, y, width, height; };
    constexpr std::array windows{
        FacialWindow{190.0f, 240.0f, 49.0f, 40.0f}, FacialWindow{315.0f, 240.0f, 49.0f, 40.0f},
        FacialWindow{255.0f, 302.0f, 43.0f, 39.0f}, FacialWindow{255.0f, 373.0f, 79.0f, 41.0f},
    };
    auto output = base.clone();
    for (int y = 0; y < base.rows; ++y) {
        const auto *reference = base.ptr<cv::Vec3b>(y);
        auto *result = output.ptr<cv::Vec3b>(y);
        const std::array pixels{donors[0].ptr<cv::Vec3b>(y), donors[1].ptr<cv::Vec3b>(y), donors[2].ptr<cv::Vec3b>(y)};
        for (int x = 0; x < base.cols; ++x) {
            std::array<float, windows.size()> masks{};
            float total = 0.0f;
            for (size_t i = 0; i < windows.size(); ++i) {
                const auto &region = windows[i];
                const float dx = (static_cast<float>(x) - region.x) / region.width;
                const float dy = (static_cast<float>(y) - region.y) / region.height;
                const float fraction = std::clamp((1.18f - dx * dx - dy * dy) / 0.57f, 0.0f, 1.0f);
                masks[i] = fraction * fraction * (3.0f - 2.0f * fraction);
                total += masks[i];
            }
            if (total == 0.0f)
                continue;
            std::array<float, 3> amount{};
            for (size_t i = 0; i < windows.size(); ++i)
                for (size_t donor = 0; donor < amount.size(); ++donor)
                    amount[donor] += weights[i][donor] * (masks[i] / std::max(total, 1.0f));
            for (int channel = 0; channel < 3; ++channel) {
                const float value = reference[x][channel];
                float adjustment = 0.0f;
                for (size_t donor = 0; donor < amount.size(); ++donor)
                    adjustment += amount[donor] * (static_cast<float>(pixels[donor][x][channel]) - value);
                result[x][channel] = cv::saturate_cast<std::uint8_t>(value + adjustment);
            }
        }
    }
    return output;
}

portrait_selection::TextureGuard read_guard(const fs::path &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Cannot open texture guard model");
    const auto json = Json::parse(stream);
    portrait_selection::TextureGuard guard{};
    const auto &coefficients = json.at("coefficients");
    if (json.at("schema") != "portrait-texture-linear-v1" ||
        json.at("feature_count") != guard.feature_count || !coefficients.is_array() ||
        coefficients.size() != guard.feature_count)
        throw std::invalid_argument("Expected a 96-feature portrait texture model, version 1");
    const auto number = [](const Json &v) {
        if (!v.is_number() || !std::isfinite(v.get<double>()))
            throw std::invalid_argument("Invalid texture model coefficient");
        return v.get<double>();
    };
    guard.bias = number(json.at("bias"));
    guard.cutoff = number(json.at("cutoff"));
    std::transform(coefficients.begin(), coefficients.end(), guard.coefficients.begin(), number);
    return guard;
}

Json routes(const std::vector<Route> &selection) {
    auto names = Json::array();
    for (Route route : selection) {
        names.push_back(route_name(route));
    }
    return names;
}

Json nullable(const std::optional<double> &value) { return value ? Json(*value) : Json(nullptr); }

Json evidence(const portrait_selection::Evidence &values) {
    return {{"clarity", values.clarity},
            {"clarity_vs_source", values.clarity_relative_to_input},
            {"replay_error", nullable(values.replay_error)}};
}

void write_result(const fs::path &file, const Result &r, bool fit_duplicate, const std::vector<Route> &selection,
                  const Json &outputs, std::optional<size_t> compared_alternate) {
    constexpr std::array<const char *, 5> regions{"jaw", "nose", "left_eye", "right_eye", "mouth"};
    Json shifts = Json::object();
    for (size_t i = 0; i < regions.size(); ++i) {
        shifts[regions[i]] = r.regional_shift[i];
    }
    Json report{
        {"selected", routes(selection)},
        {"previous_rule_selected", routes(r.original_display)},
        {"fitted_duplicate_rule_selected", routes(r.fitted_display)},
        {"fit_duplicate_enabled", fit_duplicate},
        {"mode", r.guarded_display ? "texture-guard" : (fit_duplicate ? "fit-duplicate" : "default")},
        {"texture_guard_selected", r.guarded_display ? routes(*r.guarded_display) : Json(nullptr)},
        {"replacement_texture_score", nullable(r.replacement_texture_score)},
        {"texture_cutoff", nullable(r.texture_cutoff)},
        {"input_clarity", r.input_clarity},
        {"relative_clarity", r.relative_clarity},
        {"codeformer", evidence(r.codeformer)},
        {"amd", evidence(r.amd)},
        {"regional_shift_px", shifts},
        {"visible_shape_difference", r.visible_shape_difference},
        {"replay_supported", r.replay_supported},
        {"duplicate_eligible", r.duplicate_eligible},
        {"amd_fraction", nullable(r.amd_fraction)},
        {"observed_luminance_png", "observed-luminance.png"},
        {"outputs", outputs}};
    if (compared_alternate) {
        report["mode"] = "select-by-replay";
        report["compared_alternate_index"] = *compared_alternate;
    }
    std::ofstream stream(file, std::ios::binary);
    stream << report.dump(2) << '\n';
    stream.close();
    if (!stream)
        throw std::runtime_error("Failed to save selection.json");
}

template <typename WriteRun>
fs::path publish_run(const fs::path &directory, WriteRun write_run) {
    fs::create_directories(directory);
    fs::path pending, complete;
    do {
        auto id = std::chrono::steady_clock::now().time_since_epoch().count();
        std::string name = "run-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(id);
        complete = directory / name;
        pending = directory / (name + ".tmp");
    } while (fs::exists(complete) || !fs::create_directory(pending));
    try {
        write_run(pending);
        fs::rename(pending, complete);
    } catch (...) {
        // Only remove the private, uniquely created staging folder for this call.
        std::error_code ec;
        fs::remove_all(pending, ec);
        throw;
    }
    return complete;
}

int exposure_argument(std::wstring_view input, int maximum) {
    int value = 0;
    for (wchar_t digit : input) {
        if (digit < L'0' || digit > L'9' || value > (maximum - (digit - L'0')) / 10)
            throw std::invalid_argument("Invalid numeric exposure argument");
        value = value * 10 + (digit - L'0');
    }
    if (input.empty() || value > maximum)
        throw std::invalid_argument("Exposure argument is out of range");
    return value;
}

int exposure_offset(std::wstring_view input) {
    const bool negative = input.starts_with(L'-');
    const int magnitude = exposure_argument(negative ? input.substr(1) : input,
                                            std::numeric_limits<int>::max());
    return negative ? -magnitude : magnitude;
}

std::vector<cv::Point> exposure_offsets(int radius, cv::Size size) {
    std::vector<cv::Point> offsets;
    const auto horizontal = std::min(radius, size.width - 1);
    const auto vertical = std::min(radius, size.height - 1);
    for (int y = -vertical; y <= vertical; ++y)
        for (int x = -horizontal; x <= horizontal; ++x)
            offsets.emplace_back(x, y);
    const auto order = [](cv::Point point) { return std::tuple{point.dot(point), point.y, point.x}; };
    std::sort(offsets.begin(), offsets.end(), [&](cv::Point a, cv::Point b) { return order(a) < order(b); });
    return offsets;
}

void write_exposure_report(const fs::path &directory, const Json &report) {
    std::ofstream stream(directory / "exposure-cover.json", std::ios::binary);
    stream << report.dump(2) << '\n';
    stream.close();
    if (!stream)
        throw std::runtime_error("Could not save exposure-cover.json");
}

void write_two_tap_result(const fs::path& destination, const cv::Mat& candidate, const cv::Mat& observed,
                          cv::Point shift) {
    if (cv::norm(portrait_selection::replay_two_tap(candidate, observed.size(), shift), observed,
                 cv::NORM_INF) != 0.)
        throw std::logic_error("Two-tap result did not replay the input exactly");
    write_image(destination, candidate);
}

fs::path two_tap_cover(wchar_t** argv, bool suppress_null_stripes) {
    const auto observed = read_image(argv[2]);
    const cv::Point shift(exposure_offset(argv[4]), exposure_offset(argv[5]));
    const int radius = exposure_argument(argv[6], 255);
    const auto count = static_cast<unsigned>(exposure_argument(argv[7], 64));
    const auto cover = portrait_selection::cover_two_tap(observed, shift, radius, count, suppress_null_stripes);
    return publish_run(argv[3], [&](const fs::path& directory) {
        Json report{{"schema", "two-tap-cover-v1"},
                    {"observed", "observed.png"},
                    {"tap_offset_xy", {cover.shift.x, cover.shift.y}},
                    {"clear_size_xy", {cover.clear_size.width, cover.clear_size.height}},
                    {"requested_radius_gray", radius}, {"maximum_candidates", count},
                    {"null_stripe_suppression", suppress_null_stripes},
                    {"feasible", !cover.representatives.empty()},
                    {"outputs", Json::array()}};
        write_image(directory / "observed.png", observed);
        if (!cover.representatives.empty()) {
            const auto emit = [&](const std::string& name, const cv::Mat& image) {
                write_two_tap_result(directory / name, image, observed, cover.shift);
            };
            int achieved = 0;
            for (const auto& rep : cover.representatives) {
                const auto name = "candidate-" + std::to_string(report["outputs"].size() + 1) + ".png";
                emit(name, rep.image);
                report["outputs"].push_back({{"candidate", name}, {"partition_radius_gray", rep.radius}});
                achieved = std::max(achieved, rep.radius);
            }
            emit("witness-a.png", cover.first_witness);
            emit("witness-b.png", cover.second_witness);
            report["diameter_witnesses"] = {"witness-a.png", "witness-b.png"};
            report["diameter_gray"] = static_cast<int>(cv::norm(cover.first_witness, cover.second_witness, cv::NORM_INF));
            report["optimal_single_radius_gray"] = cover.single_radius;
            report["candidate_budget_radius_lower_bound_gray"] = cover.minimum_budget_radius;
            report["independent_span_counts"] = cover.independent_span_counts;
            report["achieved_partition_radius_gray"] = achieved;
            report["requested_radius_met"] = achieved <= radius;
        }
        write_exposure_report(directory, report);
    });
}

fs::path two_tap_contrasts(wchar_t** argv) {
    const auto observed = read_image(argv[2]);
    const cv::Point shift(exposure_offset(argv[4]), exposure_offset(argv[5]));
    std::ifstream stream(fs::path(argv[6]), std::ios::binary);
    if (!stream)
        throw std::runtime_error("Could not open the contrast manifest");
    const auto job = Json::parse(stream);
    const auto number = [](const Json& value, int maximum) {
        if (!value.is_number_integer() || value < 0 || value > maximum)
            throw std::invalid_argument("Expected a nonnegative integer contrast parameter within range");
        return value.get<int>();
    };
    const auto rectangle = [&](const Json& value) {
        if (!value.is_array() || value.size() != 4)
            throw std::invalid_argument("Expected a contrast rectangle [x, y, width, height]");
        const auto n = [&](std::size_t i) { return number(value.at(i), std::numeric_limits<int>::max()); };
        return cv::Rect(n(0), n(1), n(2), n(3));
    };
    const int deviation = number(job.contains("max_deviation_gray") ? job.at("max_deviation_gray") : Json(255), 255);
    const int subdivisions = number(job.contains("subdivisions_per_side") ? job.at("subdivisions_per_side") : Json(1), 16);
    const bool joint_cover = job.value("joint_cover", false);
    const auto& catalog = job.at("contrasts");
    if (!catalog.is_object() || catalog.empty() || catalog.size() > 16)
        throw std::invalid_argument("Expected one to sixteen named contrasts");
    std::vector<portrait_selection::TwoTapContrast> features;
    for (const auto& value : catalog)
        features.push_back({rectangle(value.at("positive")), rectangle(value.at("negative"))});
    const auto start = std::chrono::steady_clock::now();
    const auto audit = portrait_selection::audit_two_tap_contrasts(observed, shift, features, deviation, subdivisions,
                                                                   joint_cover);
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return publish_run(argv[3], [&](const fs::path& directory) {
        Json report{{"schema", "two-tap-contrasts-v1"}, {"observed", "observed.png"},
                    {"tap_offset_xy", {audit.shift.x, audit.shift.y}},
                    {"clear_size_xy", {audit.clear_size.width, audit.clear_size.height}},
                    {"whole_quantized_domain", deviation == 255}, {"max_deviation_gray", deviation},
                    {"subdivisions_per_side", subdivisions},
                    {"feasible", !audit.anchor.empty()}, {"contrasts", Json::object()}, {"compute_ms", elapsed}};
        write_image(directory / "observed.png", observed);
        if (!audit.anchor.empty()) {
            write_two_tap_result(directory / "anchor.png", audit.anchor, observed, audit.shift);
            report["anchor"] = "anchor.png";
            const auto emit = [&](const auto& range, const std::string& prefix, std::int64_t units) {
                const auto lower = prefix + "-min.png";
                const auto upper = prefix + "-max.png";
                write_two_tap_result(directory / lower, range.minimum_witness, observed, audit.shift);
                write_two_tap_result(directory / upper, range.maximum_witness, observed, audit.shift);
                const auto span = range.maximum - range.minimum;
                Json samples = Json::array();
                for (std::size_t j = 0; j < range.samples.size(); ++j) {
                    const auto name = prefix + "-sample-" + std::to_string(j + 1) + ".png";
                    write_two_tap_result(directory / name, range.samples[j].image, observed, audit.shift);
                    samples.push_back({{"image", name}, {"value", range.samples[j].value}});
                }
                return Json{{"minimum", range.minimum}, {"maximum", range.maximum},
                    {"anchor_value", range.anchor_value}, {"gray_normalizer", units},
                    {"contrast_cover_radius_upper_bound", range.cover_radius}, {"samples", samples},
                    {"anchor_cover_radius", std::max(range.maximum - range.anchor_value,
                                                     range.anchor_value - range.minimum)},
                    {"single_cover_radius_lower_bound", (span + 1) / 2},
                    {"minimum_witness", lower}, {"maximum_witness", upper}};
            };
            const auto normalizer = [&](std::size_t i) {
                const auto& rect = features[i].positive;
                return static_cast<std::int64_t>(rect.width) * rect.height * 256;
            };
            auto entry = catalog.begin();
            std::vector<std::string> names;
            for (std::size_t i = 0; i < audit.ranges.size(); ++i, ++entry) {
                names.push_back(entry.key());
                report["contrasts"][entry.key()] =
                    emit(audit.ranges[i], "contrast-" + std::to_string(i + 1), normalizer(i));
            }
            if (audit.joint) {
                const auto bound = [](const auto& radius) {
                    return Json{{"lower_bound", radius.lower_bound}, {"upper_bound", radius.upper_bound}};
                };
                const auto& joint = *audit.joint;
                auto& result = report["joint"];
                result = {{"contrast_order", names}, {"gray_normalizer", normalizer(0)},
                    {"anchor_l1_radius", joint.anchor_l1_radius}, {"axis_bank_linf_radius", bound(joint.axis_bank)},
                    {"joint_bank_linf_radius", bound(joint.joint_bank)}, {"directions", Json::array()}};
                for (std::size_t i = 0; i < joint.directions.size(); ++i) {
                    const auto& direction = joint.directions[i];
                    auto saved = emit(direction.range, "joint-" + std::to_string(i + 1), normalizer(0));
                    saved["signs"] = std::vector<int>(direction.signs.begin(), direction.signs.begin() + features.size());
                    result["directions"].push_back(std::move(saved));
                }
            }
        }
        write_exposure_report(directory, report);
    });
}

void write_weighted_two_tap_result(const fs::path& target, const portrait_selection::WeightedTwoTapResult& candidate,
                                   const cv::Mat& observed) {
    if (cv::norm(portrait_selection::replay_weighted_two_tap(candidate.image, observed.size(), candidate.shift,
                                                            candidate.weights), observed, cv::NORM_INF) != 0.)
        throw std::logic_error("Weighted two-tap candidate did not replay the observation");
    write_image(target, candidate.image);
}

fs::path weighted_two_tap(wchar_t** argv) {
    const auto observed = read_image(argv[2]);
    const cv::Point shift(exposure_offset(argv[4]), exposure_offset(argv[5]));
    const portrait_selection::TwoTapWeights weights{exposure_argument(argv[6], 16), exposure_argument(argv[7], 16)};
    const auto candidate = portrait_selection::reconstruct_weighted_two_tap(observed, shift, weights);
    return publish_run(argv[3], [&](const fs::path& directory) {
        Json report{{"schema", "weighted-two-tap-v1"}, {"observed", "observed.png"},
                    {"tap_offset_xy", {candidate.shift.x, candidate.shift.y}},
                    {"tap_weights", {candidate.weights.first, candidate.weights.second}},
                    {"clear_size_xy", {candidate.clear_size.width, candidate.clear_size.height}},
                    {"feasible", !candidate.image.empty()}};
        write_image(directory / "observed.png", observed);
        if (!candidate.image.empty()) {
            write_weighted_two_tap_result(directory / "candidate.png", candidate, observed);
            write_image(directory / "guide.png", candidate.guide);
            report["candidate"] = "candidate.png";
            report["guide"] = "guide.png";
            report["minimum_guide_radius_gray"] = candidate.guide_radius;
        }
        write_exposure_report(directory, report);
    });
}

portrait_selection::BoxMotionOptions box_motion_options(int argc, wchar_t** argv, int next, bool allow_guide) {
    portrait_selection::BoxMotionOptions options;
    if (allow_guide && next < argc && !std::wstring_view(argv[next]).starts_with(L"--"))
        options.guide = read_image(argv[next++]);
    while (next + 1 < argc) {
        const std::wstring_view flag(argv[next]);
        if (flag == L"--capture-error-gray" && !options.capture_error_limit) {
            options.capture_error_limit = exposure_argument(argv[next + 1], 255);
        } else if (flag == L"--guide-observation" && options.guide_observation.empty() && options.guide.empty()) {
            options.guide_observation = read_image(argv[next + 1]);
        } else if (allow_guide && flag == L"--guide-error-gray" && !options.guide_error_limit) {
            options.guide_error_limit = exposure_argument(argv[next + 1], 255);
        } else if (allow_guide && flag == L"--guide-mask" && options.guide_mask.empty()) {
            options.guide_mask = read_image(argv[next + 1], cv::IMREAD_GRAYSCALE);
        } else {
            throw std::invalid_argument("Invalid or repeated box-motion option");
        }
        next += 2;
    }
    if (next != argc)
        throw std::invalid_argument("Missing box-motion option value");
    return options;
}

void write_box_motion_result(const fs::path& directory, const cv::Mat& observed,
                             const portrait_selection::BoxMotionResult& candidate, int samples,
                             const portrait_selection::BoxMotionOptions& options,
                             const std::string& suffix, Json& report) {
    report["feasible"] = !candidate.image.empty();
    const bool certify = options.capture_error_limit || options.guide_error_limit;
    if (candidate.image.empty()) {
        if (certify)
            report["minimum_capture_error_lower_bound_gray"] = options.capture_error_limit.value_or(0) + 1;
        return;
    }
    const auto reproduced = portrait_selection::replay_box_motion(candidate.image, observed.size(),
                                                                  candidate.step, samples);
    const int measured_error = static_cast<int>(cv::norm(reproduced, observed, cv::NORM_INF));
    if (measured_error != candidate.replay_radius)
        throw std::logic_error("Box motion candidate did not attain the certified replay error");
    const auto image_name = "candidate" + suffix + ".png";
    const auto guide_name = "guide" + suffix + ".png";
    write_image(directory / image_name, candidate.image);
    write_image(directory / guide_name, candidate.guide);
    report["candidate"] = image_name;
    report["guide"] = guide_name;
    report["minimum_guide_radius_gray"] = candidate.guide_radius;
    report["guide_response_device"] = !options.guide.empty() ? "supplied" :
        (candidate.used_opencl ? "opencl-gpu" : "cpu");
    if (options.guide_error_limit) {
        const int error = static_cast<int>(
            cv::norm(candidate.image, candidate.guide, cv::NORM_INF, options.guide_mask));
        if (error > *options.guide_error_limit)
            throw std::logic_error("Box motion candidate exceeds its guide limit");
        report["guide_error_gray"] = error;
    }
    if (certify) {
        const auto replay_name = "replay" + suffix + ".png";
        write_image(directory / replay_name, reproduced);
        report["minimum_capture_error_gray"] = measured_error;
        report["replay"] = replay_name;
    }
}

fs::path box_motion(int argc, wchar_t** argv) {
    const auto observed = read_image(argv[2]);
    const cv::Point step(exposure_offset(argv[4]), exposure_offset(argv[5]));
    const auto samples = exposure_argument(argv[6], 16);
    const auto options = box_motion_options(argc, argv, 7, true);
    const auto candidate = portrait_selection::reconstruct_box_motion(observed, step, samples, options);
    return publish_run(argv[3], [&](const fs::path& directory) {
        Json report{{"schema", "box-motion-v1"}, {"observed", "observed.png"},
                    {"step_xy", {candidate.step.x, candidate.step.y}}, {"exposure_samples", samples},
                    {"clear_size_xy", {candidate.clear_size.width, candidate.clear_size.height}}};
        write_image(directory / "observed.png", observed);
        if (options.capture_error_limit || options.guide_error_limit)
            report["maximum_capture_error_gray"] = options.capture_error_limit.value_or(0);
        if (options.guide_error_limit)
            report["maximum_guide_error_gray"] = *options.guide_error_limit;
        if (!options.guide_mask.empty()) {
            write_image(directory / "guide-mask.png", options.guide_mask);
            report["guide_mask"] = "guide-mask.png";
        }
        write_box_motion_result(directory, observed, candidate, samples, options, "", report);
        write_exposure_report(directory, report);
    });
}

fs::path box_motion_blind(int argc, wchar_t** argv) {
    const auto observed = read_image(argv[2]);
    const int max_step = exposure_argument(argv[4], 6);
    const int max_samples = exposure_argument(argv[5], 16);
    const auto max_checked = static_cast<std::size_t>(exposure_argument(argv[6], 64));
    const auto capacity = static_cast<std::size_t>(exposure_argument(argv[7], 64));
    const auto options = box_motion_options(argc, argv, 8, false);
    if (!options.guide_observation.empty() && options.guide_observation.size() != observed.size())
        throw std::invalid_argument("A guide observation must match the motion observation");
    const auto ranked = portrait_selection::rank_box_motion(observed, max_step, max_samples,
                                                             options.capture_error_limit.value_or(0));
    return publish_run(argv[3], [&](const fs::path& directory) {
        Json report{{"schema", "box-motion-blind-v1"}, {"observed", "observed.png"},
                    {"maximum_step", max_step}, {"maximum_exposure_samples", max_samples},
                    {"maximum_checked", max_checked}, {"maximum_candidates", capacity},
                    {"models", Json::array()}};
        write_image(directory / "observed.png", observed);
        if (options.capture_error_limit)
            report["maximum_capture_error_gray"] = *options.capture_error_limit;
        std::size_t emitted = 0;
        std::size_t checked = 0;
        for (const auto& model : ranked) {
            Json entry{{"step_xy", {model.step.x, model.step.y}}, {"exposure_samples", model.samples},
                       {"spectral_evidence", model.spectral_evidence}};
            if (checked < max_checked && emitted < capacity) {
                ++checked;
                const auto candidate = portrait_selection::reconstruct_box_motion(observed, model.step,
                                                                                  model.samples, options);
                write_box_motion_result(directory, observed, candidate, model.samples, options,
                                        "-" + std::to_string(emitted + 1), entry);
                emitted += !candidate.image.empty();
            }
            report["models"].push_back(std::move(entry));
        }
        report["checked_count"] = checked;
        report["candidate_count"] = emitted;
        report["all_ranked_models_checked"] = checked == ranked.size();
        write_exposure_report(directory, report);
    });
}

fs::path compound_motion(int argc, wchar_t** argv) {
    const auto observed = read_image(argv[2]);
    const auto guide = read_image(argv[9]);
    portrait_selection::MotionDefocusOptions options;
    options.step = {exposure_offset(argv[4]), exposure_offset(argv[5])};
    options.samples = exposure_argument(argv[6], 16);
    const auto parse_sigma = [](const std::wstring& value) {
        std::size_t used = 0;
        const double sigma = std::stod(value, &used);
        if (used != value.size())
            throw std::invalid_argument("Invalid defocus scale");
        return sigma;
    };
    options.sigma = parse_sigma(argv[7]);
    options.target_error = exposure_argument(argv[8], 255);
    options.guide_limit = exposure_argument(argv[10], 255);
    options.iterations = exposure_argument(argv[11], 1024);
    if ((argc - 12) % 2 != 0)
        throw std::invalid_argument("Missing compound motion option value");
    for (int i = 12; i < argc; i += 2) {
        const std::wstring_view flag(argv[i]);
        if (flag == L"--guide-mask" && options.mask.empty())
            options.mask = read_image(argv[i + 1], cv::IMREAD_GRAYSCALE);
        else if (flag == L"--initial" && options.initial.empty())
            options.initial = read_image(argv[i + 1]);
        else if (flag == L"--sigma-y" && !options.sigma_y)
            options.sigma_y = parse_sigma(argv[i + 1]);
        else
            throw std::invalid_argument("Invalid or repeated compound motion option");
    }
    const auto result = portrait_selection::project_motion_defocus(observed, guide, options);
    return publish_run(argv[3], [&](const fs::path& directory) {
        const auto& roi = result.portrait_region;
        Json report{{"schema", options.sigma_y ? "compound-motion-v2" : "compound-motion-v1"},
                    {"observed", "observed.png"},
                    {"candidate", "candidate.png"}, {"portrait", "portrait.png"}, {"replay", "replay.png"},
                    {"guide", "guide.png"}, {"step_xy", {result.step.x, result.step.y}},
                    {"exposure_samples", options.samples},
                    {options.sigma_y ? "defocus_sigma_xy" : "defocus_sigma",
                     options.sigma_y ? Json::array({options.sigma, *options.sigma_y}) : Json(options.sigma)},
                    {"target_capture_error_gray", options.target_error}, {"iterations", options.iterations},
                    {"maximum_guide_error_gray", options.guide_limit}, {"guide_error_gray", result.guide_error},
                    {"measured_capture_error_gray", result.measured_error},
                    {"capture_error_lower_bound_gray", result.replay_lower_bound},
                    {"within_target", result.measured_error <= options.target_error}, {"solver_device", "cpu"},
                    {"portrait_region_xywh", {roi.x, roi.y, roi.width, roi.height}}};
        write_image(directory / "observed.png", observed);
        write_image(directory / "guide.png", guide);
        write_image(directory / "candidate.png", result.canvas);
        write_image(directory / "portrait.png", result.canvas(roi));
        write_image(directory / "replay.png", result.replay);
        if (!options.mask.empty()) {
            write_image(directory / "guide-mask.png", options.mask);
            report["guide_mask"] = "guide-mask.png";
        }
        write_exposure_report(directory, report);
    });
}

fs::path two_tap_blind(wchar_t** argv, bool weighted = false) {
    const auto observed = read_image(argv[2]);
    const auto extent = exposure_argument(argv[4], 64);
    const auto capacity = static_cast<std::size_t>(exposure_argument(argv[5], 64));
    portrait_selection::TwoTapWeights weights;
    if (weighted)
        weights = {exposure_argument(argv[6], 16), exposure_argument(argv[7], 16)};
    const auto search = portrait_selection::rank_two_tap_shifts(observed, extent, weights);
    const auto& shifts = search.offsets;
    const int x_max = std::min(extent, observed.cols), y_max = std::min(extent, observed.rows);
    return publish_run(argv[3], [&](const fs::path& directory) {
        Json report{{"schema", weighted ? "weighted-two-tap-blind-v1" : "two-tap-blind-v1"}, {"observed", "observed.png"},
                    {"maximum_shift_pixels", extent},
                    {"tested_offset_count", x_max * (2 * y_max + 1) + y_max},
                    {"compatible_offset_count", shifts.size()}, {"maximum_models", capacity},
                    {"feasibility_device", search.used_opencl ? "opencl-gpu" : "cpu"},
                    {"all_compatible_offsets_represented", shifts.size() <= capacity},
                    {"offsets", Json::array()}};
        if (weighted) {
            report["tap_weights"] = {weights.first, weights.second};
            report["feasibility_ms"] = search.feasibility_milliseconds;
        }
        write_image(directory / "observed.png", observed);
        for (std::size_t i = 0; i < shifts.size(); ++i) {
            const auto& shift = shifts[i];
            Json entry{{"tap_offset_xy", {shift.offset.x, shift.offset.y}},
                       {"spectral_evidence", shift.spectral_evidence}};
            if (i < capacity) {
                const auto name = "candidate-" + std::to_string(i + 1) + ".png";
                if (weighted) {
                    const auto candidate = portrait_selection::reconstruct_weighted_two_tap(observed, shift.offset, weights);
                    if (candidate.image.empty())
                        throw std::logic_error("A feasible weighted two-tap shift did not produce a candidate");
                    write_weighted_two_tap_result(directory / name, candidate, observed);
                    entry["minimum_guide_radius_gray"] = candidate.guide_radius;
                } else {
                    const auto cover = portrait_selection::cover_two_tap(observed, shift.offset, 128, 1, true);
                    if (cover.representatives.size() != 1)
                        throw std::logic_error("A feasible two-tap shift did not produce a representative");
                    write_two_tap_result(directory / name, cover.representatives.front().image, observed, cover.shift);
                    entry["optimal_single_radius_gray"] = cover.single_radius;
                }
                entry["candidate"] = name;
            }
            report["offsets"].push_back(std::move(entry));
        }
        write_exposure_report(directory, report);
    });
}

std::array<cv::Point2f, 98> parse_landmarks(const Json& values) {
    std::array<cv::Point2f, 98> points;
    if (!values.is_array() || values.size() != points.size())
        throw std::invalid_argument("Each facial shape must have 98 landmarks");
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& entry = values.at(i);
        if (!entry.is_array() || entry.size() != 2 || !entry.at(0).is_number() || !entry.at(1).is_number())
            throw std::invalid_argument("A facial landmark must contain two numeric coordinates");
        points[i] = {entry.at(0).get<float>(), entry.at(1).get<float>()};
    }
    return points;
}

portrait_selection::RegionResponses parse_motion_caps(const Json& values) {
    portrait_selection::RegionResponses caps;
    if (!values.is_array() || values.size() != caps.size())
        throw std::invalid_argument("Expected one motion cap per facial region");
    for (size_t i = 0; i < caps.size(); ++i) {
        if (!values[i].is_number())
            throw std::invalid_argument("Motion caps must be numeric");
        caps[i] = values[i].get<float>();
    }
    return caps;
}

portrait_selection::ExposurePhases read_phases(wchar_t** paths) {
    portrait_selection::ExposurePhases frames;
    for (size_t i = 0; i < frames.size(); ++i)
        frames[i] = read_image(paths[i]);
    return frames;
}

fs::path publish_discrete_exposures(const fs::path& output, const portrait_selection::DiscreteExposure& alternatives,
                                    bool rebuild_from_seeds) {
    return publish_run(output, [&](const fs::path& pending) {
        Json report{{"schema", "discrete-local-exposure-v1"}, {"parents", rebuild_from_seeds ? "generated" : "supplied"},
                    {"pairs", {{0, 3}, {1, 2}}},
                    {"evidence", alternatives.evidence}, {"alternatives", Json::object()}};
        for (size_t i = 0; i < alternatives.patterns.size(); ++i) {
            const std::string pattern(alternatives.patterns[i]);
            const auto& frames = alternatives.alternatives[i];
            Json paths = Json::array();
            for (size_t phase = 0; phase < frames.size(); ++phase) {
                const auto name = pattern + "-phase-" + std::to_string(phase) + ".png";
                write_image(pending / name, frames[phase]);
                paths.push_back(name);
            }
            report["alternatives"][pattern] = {{"photos", std::move(paths)}, {"weights", alternatives.weights[i]}};
        }
        write_exposure_report(pending, report);
    });
}

fs::path enumerate_discrete_exposures(wchar_t** argv, bool rebuild_from_seeds) {
    std::ifstream shapes(fs::path(argv[3]), std::ios::binary);
    if (!shapes)
        throw std::invalid_argument("Unable to open exposure shape file");
    const auto geometry = Json::parse(shapes);
    const auto observed = parse_landmarks(geometry.at("raw"));
    const auto anchor = parse_landmarks(geometry.at("first"));
    const auto observation = read_image(argv[2]);
    const auto fixed = read_phases(argv + 5);
    const auto alternatives = rebuild_from_seeds
        ? portrait_selection::generate_local_exposures(observation, fixed, observed, anchor,
                                                       parse_motion_caps(geometry.at("motion_caps")))
        : portrait_selection::enumerate_local_exposures(observation, fixed, read_phases(argv + 9), observed, anchor);
    return publish_discrete_exposures(argv[4], alternatives, rebuild_from_seeds);
}

fs::path generate_discrete_exposures(wchar_t** argv) {
    std::ifstream prior(fs::path(argv[5]), std::ios::binary);
    if (!prior)
        throw std::invalid_argument("Unable to open the exposure motion prior");
    const auto caps = parse_motion_caps(Json::parse(prior).at("caps_512"));
    const auto observation = read_image(argv[2]);
    portrait_selection::Selector selector(argv[3]);
    const auto observed = selector.describe_shape(observation);
    const auto anchor = selector.describe_shape(read_image(argv[4]));
    const auto alternatives = portrait_selection::generate_local_exposures(
        observation, read_phases(argv + 7), observed.points, anchor.points, caps);
    return publish_discrete_exposures(argv[6], alternatives, true);
}

fs::path short_exposure_pair(wchar_t **argv, int argc) {
    using portrait_selection::ShortExposureCamera;
    int next = 7;
    int tolerance = 0;
    int budget = 0;
    if (next < argc && std::wstring_view(argv[next]) == L"--capture-error") {
        if (argc - next < 3)
            throw std::invalid_argument("Capture error requires both a maximum gray difference and a channel count");
        tolerance = exposure_argument(argv[next + 1], 255);
        budget = exposure_argument(argv[next + 2], std::numeric_limits<int>::max());
        next += 3;
    }
    if (argc - next < 2 || (argc - next) % 2 != 0)
        throw std::invalid_argument("Supply an even number of proposals in consecutive pairs");
    const auto source = read_image(argv[2]);
    const auto short_weight = exposure_argument(argv[4], ShortExposureCamera::max_weight);
    const auto long_weight = exposure_argument(argv[5], ShortExposureCamera::max_weight);
    const auto companion_tolerance = exposure_argument(argv[6], 255);
    const portrait_selection::ShortExposurePair camera(short_weight, long_weight, companion_tolerance);
    return publish_run(argv[3], [&](const fs::path &directory) {
        const Json configuration{{"each_short_weight", short_weight}, {"long_weight", long_weight},
                                 {"companion_tolerance_gray", companion_tolerance},
                                 {"capture_tolerance_gray", tolerance}, {"maximum_changed_channels", budget}};
        Json report{{"schema", "short-pair-exposure-rgb8-v1"}, {"configuration", configuration},
                    {"observed", "observed.png"}, {"outputs", Json::array()}};
        write_image(directory / "observed.png", source);
        for (int i = next; i < argc; i += 2) {
            const auto first = read_image(argv[i]);
            const auto second = read_image(argv[i + 1]);
            const auto projected = camera.project(source, first, second, tolerance, budget);
            const auto rendered = camera.replay(projected);
            cv::Mat difference;
            cv::absdiff(rendered, source, difference);
            const auto error = static_cast<int>(cv::norm(difference, cv::NORM_INF));
            const auto changed = cv::countNonZero(difference.reshape(1));
            if (error > tolerance || changed > budget ||
                cv::norm(projected.companion, source, cv::NORM_INF) > companion_tolerance)
                throw std::runtime_error("Paired exposures failed the stated capture and companion error limits");
            const auto label = std::to_string(report["outputs"].size() + 1);
            const auto a = "short-a-" + label + ".png";
            const auto b = "short-b-" + label + ".png";
            const auto c = "long-" + label + ".png";
            const auto r = "replay-" + label + ".png";
            write_image(directory / a, projected.first);
            write_image(directory / b, projected.second);
            write_image(directory / c, projected.companion);
            write_image(directory / r, rendered);
            Json entry{{"first", a}, {"second", b}, {"companion", c}, {"replay", r},
                       {"backend", projected.used_gpu ? "OpenCL GPU" : "CPU"},
                       {"capture_error_gray", error}, {"changed_channels", changed},
                       {"first_squared_change", std::llround(cv::norm(projected.first, first, cv::NORM_L2SQR))},
                       {"second_squared_change", std::llround(cv::norm(projected.second, second, cv::NORM_L2SQR))}};
            report["outputs"].push_back(std::move(entry));
        }
        write_exposure_report(directory, report);
    });
}

fs::path short_exposure_shared(wchar_t **argv, int argc) {
    using portrait_selection::ShortExposureCamera;
    using portrait_selection::ShortExposurePair;
    const auto source = read_image(argv[2]);
    const auto mask = read_image(argv[3], cv::IMREAD_GRAYSCALE);
    const auto short_weight = exposure_argument(argv[5], ShortExposureCamera::max_weight);
    const auto long_weight = exposure_argument(argv[6], ShortExposureCamera::max_weight);
    const auto companion_limit = exposure_argument(argv[7], 255);
    const auto tolerance = exposure_argument(argv[8], 255);
    const auto budget = exposure_argument(argv[9], std::numeric_limits<int>::max());
    const ShortExposurePair camera(short_weight, long_weight, companion_limit);
    int first_phase = 10;
    std::optional<int> retained_separation;
    std::optional<int> mean_block_side;
    if (argc == 20) {
        const std::wstring_view mode = argv[first_phase];
        if (mode == L"--retain-separation")
            retained_separation = exposure_argument(argv[first_phase + 1], 100);
        else if (mode == L"--preserve-block-means")
            mean_block_side = exposure_argument(argv[first_phase + 1], ShortExposurePair::max_mean_block_side);
        else
            throw std::invalid_argument("Expected --retain-separation percent or --preserve-block-means side");
        first_phase += 2;
    }
    const auto result = camera.project_shared(source, mask, read_phases(argv + first_phase),
                                              read_phases(argv + first_phase + 4), tolerance, budget,
                                              retained_separation, mean_block_side);
    return publish_run(argv[4], [&](const fs::path &directory) {
        Json report{{"schema", "short-shared-exposure-rgb8-v1"}, {"mask", "sensor-mask.png"},
                    {"observed", "observed.png"}, {"frames", Json::array()}, {"pairs", Json::array()},
                    {"configuration", {{"each_short_weight", short_weight}, {"long_weight", long_weight},
                        {"companion_tolerance_gray", companion_limit}, {"capture_tolerance_gray", tolerance},
                        {"maximum_changed_channels", budget}}},
                    {"modified_channels", result.modified_channels},
                    {"constrained_channels", result.constrained_channels},
                    {"phase_refined_channels", result.phase_refined_channels}};
        if (retained_separation)
            report["configuration"]["retained_separation_percent"] = *retained_separation;
        if (mean_block_side)
            report["configuration"]["mean_block_side"] = *mean_block_side;
        write_image(directory / "sensor-mask.png", mask);
        write_image(directory / "observed.png", source);
        for (std::size_t i = 0; i < result.frames.size(); ++i) {
            const auto name = "short-" + std::to_string(i + 1) + ".png";
            write_image(directory / name, result.frames[i]);
            report["frames"].push_back(name);
        }
        for (std::size_t i = 0; i < result.companions.size(); ++i) {
            const auto stem = std::to_string(i + 1);
            const auto companion = "long-" + stem + ".png";
            const auto replay = "replay-" + stem + ".png";
            write_image(directory / companion, result.companions[i]);
            write_image(directory / replay, camera.replay(
                {result.frames[i], result.frames[3 - i], result.companions[i]}));
            report["pairs"].push_back({{"first", i + 1}, {"second", 4 - i}, {"companion", companion},
                {"replay", replay}, {"capture_error_gray", result.peak_error[i]},
                {"changed_channels", result.changed_channels[i]}});
        }
        write_exposure_report(directory, report);
    });
}

Json independent_display(const fs::path& directory, const fs::path& model, const cv::Mat& source,
                         const std::vector<cv::Mat>& candidates,
                         const std::vector<portrait_selection::IndependentCaptureComparison>& capture);

fs::path short_exposure(wchar_t **argv, int argc, bool project) {
    using Camera = portrait_selection::ShortExposureCamera;
    using Cover = portrait_selection::ShortExposureCover;
    int next_arg = project ? 7 : 9;
    bool limited_error = false;
    int capture_tolerance = 0;
    int channel_budget = 0;
    std::optional<cv::Point> fixed_offset;
    std::optional<int> radius;
    std::optional<fs::path> mask_path;
    std::optional<fs::path> display_model;
    std::optional<fs::path> paired_manifest;
    bool joint_display = false;
    while (next_arg < argc) {
        const std::wstring_view flag(argv[next_arg]);
        if (flag == L"--capture-error") {
            if (limited_error || argc - next_arg < 3)
                throw std::invalid_argument("Specify capture error once with a gray difference and a channel count");
            limited_error = true;
            capture_tolerance = exposure_argument(argv[next_arg + 1], 255);
            channel_budget = exposure_argument(argv[next_arg + 2], std::numeric_limits<int>::max());
            next_arg += 3;
        } else if (flag == L"--short-offset") {
            if (fixed_offset || radius || argc - next_arg < 3)
                throw std::invalid_argument("Specify one translation using horizontal and vertical offsets");
            fixed_offset = cv::Point{exposure_offset(argv[next_arg + 1]), exposure_offset(argv[next_arg + 2])};
            next_arg += 3;
        } else if (flag == L"--translation-radius") {
            if (!project || radius || fixed_offset || argc - next_arg < 2)
                throw std::invalid_argument("Translation search is only for projection and requires a single radius");
            radius = exposure_argument(argv[next_arg + 1], 8);
            next_arg += 2;
        } else if (flag == L"--sensor-mask") {
            if (mask_path || argc - next_arg < 2)
                throw std::invalid_argument("Specify one sensor mask image");
            mask_path = argv[next_arg + 1];
            next_arg += 2;
        } else if (flag == L"--paired-display") {
            if (!project || display_model || argc - next_arg < 3)
                throw std::invalid_argument("Paired display requires one landmark model and one paired image list");
            display_model = argv[next_arg + 1];
            paired_manifest = argv[next_arg + 2];
            next_arg += 3;
        } else if (flag == L"--joint-display") {
            if (!project || joint_display)
                throw std::invalid_argument("Joint display is only available once during projection");
            joint_display = true;
            ++next_arg;
        } else {
            break;
        }
    }
    if (joint_display && !display_model)
        throw std::invalid_argument("Joint display requires --paired-display");
    if (project ? next_arg >= argc : argc - next_arg > 1)
        throw std::invalid_argument("Expected projection inputs or one previous exposure page");
    const bool continued = !project && next_arg < argc;
    const bool moving = fixed_offset.has_value() || radius.has_value();
    const char* schema = mask_path ? "short-exposure-rgb8-v4" : (moving ? "short-exposure-rgb8-v3" :
        (limited_error ? "short-exposure-rgb8-v2" : "short-exposure-rgb8-v1"));
    const auto source = read_image(argv[2]);
    const auto valid = mask_path ? read_image(*mask_path, cv::IMREAD_GRAYSCALE) : cv::Mat{};
    const int short_weight = exposure_argument(argv[4], Camera::max_weight);
    const int long_weight = exposure_argument(argv[5], Camera::max_weight);
    const int tolerance = exposure_argument(argv[6], 255);
    const Camera camera(short_weight, long_weight, tolerance);
    const cv::Point offset = fixed_offset.value_or(cv::Point{});
    const Cover cover(source, camera, capture_tolerance, channel_budget, offset, valid);
    const auto offsets = radius ? exposure_offsets(*radius, source.size()) : std::vector<cv::Point>{};
    std::vector<cv::Mat> display_candidates;
    std::vector<portrait_selection::IndependentCaptureComparison> display_capture;
    if (paired_manifest) {
        std::ifstream stream(*paired_manifest, std::ios::binary);
        if (!stream)
            throw std::runtime_error("Could not open the paired image list");
        const auto list = Json::parse(stream);
        if (!list.is_array() || list.size() != static_cast<std::size_t>(argc - next_arg))
            throw std::invalid_argument("Expected one paired image path for each independent proposal");
        display_candidates.reserve(2 * list.size());
        for (const auto& item : list) {
            const auto name = item.get<std::string>();
            display_candidates.push_back(read_image(paired_manifest->parent_path() /
                                                    fs::path(std::u8string(name.begin(), name.end()))));
        }
    }
    return publish_run(argv[3], [&](const fs::path &directory) {
        Json configuration{{"short_weight", short_weight}, {"long_weight", long_weight},
                           {"companion_tolerance_gray", tolerance}};
        if (limited_error) {
            configuration["capture_tolerance_gray"] = capture_tolerance;
            configuration["maximum_changed_channels"] = channel_budget;
        }
        if (fixed_offset)
            configuration["short_offset_xy"] = {offset.x, offset.y};
        if (radius) {
            configuration["translation_radius"] = *radius;
            configuration["search_offset_count"] = offsets.size();
        }
        Json report{{"schema", schema}, {"configuration", configuration},
                    {"observed", "observed.png"}, {"outputs", Json::array()}};
        write_image(directory / "observed.png", source);
        if (mask_path) {
            report["sensor_mask"] = "sensor-mask.png";
            write_image(directory / "sensor-mask.png", valid);
        }
        if (!radius) {
            report["lower"] = "lower.png";
            report["upper"] = "upper.png";
            write_image(directory / "lower.png", cover.allowed_bounds().lower);
            write_image(directory / "upper.png", cover.allowed_bounds().upper);
            if (limited_error) {
                report["exact_lower"] = "exact-lower.png";
                report["exact_upper"] = "exact-upper.png";
                write_image(directory / "exact-lower.png", cover.exact_bounds().lower);
                write_image(directory / "exact-upper.png", cover.exact_bounds().upper);
            }
        }
        const auto emit = [&](const cv::Mat &short_frame, const cv::Mat &on_sensor, cv::Point shift,
                              std::optional<std::int64_t> distance = std::nullopt) {
            const auto long_frame = camera.companion(source, on_sensor);
            cv::Mat difference;
            cv::absdiff(camera.replay(on_sensor, long_frame), source, difference);
            const auto error = cv::norm(difference, cv::NORM_INF);
            const int changed = limited_error ? cv::countNonZero(difference.reshape(1)) : 0;
            if (error > capture_tolerance || changed > channel_budget)
                throw std::runtime_error("Short and long exposure frames exceeded the capture error bounds");
            if (joint_display) {
                const auto& paired = display_candidates[report["outputs"].size()];
                const auto aligned = radius ? Cover(source, camera, capture_tolerance, channel_budget, shift, valid)
                    .short_frame_on_sensor(paired) : cover.short_frame_on_sensor(paired);
                const auto prior_companion = camera.companion(source, aligned);
                cv::Mat prior_difference;
                cv::absdiff(camera.replay(aligned, prior_companion), source, prior_difference);
                display_capture.push_back({static_cast<int>(cv::norm(prior_difference, cv::NORM_INF)),
                    static_cast<int>(error), static_cast<std::size_t>(cv::countNonZero(prior_difference.reshape(1))),
                    static_cast<std::size_t>(changed)});
            }
            const auto label = std::to_string(report["outputs"].size() + 1);
            const auto candidate = "short-" + label + ".png";
            const auto witness = "long-" + label + ".png";
            write_image(directory / candidate, short_frame);
            write_image(directory / witness, long_frame);
            Json entry{{"candidate", candidate}, {"companion", witness}};
            if (moving || mask_path) {
                const auto aligned = "sensor-short-" + label + ".png";
                write_image(directory / aligned, on_sensor);
                entry["sensor_short"] = aligned;
            }
            if (moving) {
                entry["short_offset_xy"] = {shift.x, shift.y};
                entry["overlap_pixels"] = static_cast<std::int64_t>(source.cols - std::abs(shift.x)) *
                    (source.rows - std::abs(shift.y));
            }
            if (distance)
                entry["squared_candidate_change"] = *distance;
            if (limited_error) {
                entry["capture_error_gray"] = static_cast<int>(error);
                entry["changed_channels"] = changed;
            }
            report["outputs"].push_back(std::move(entry));
            if (display_model)
                display_candidates.push_back(short_frame);
        };
        if (project) {
            for (int i = next_arg; i < argc; ++i) {
                const auto proposal = read_image(argv[i]);
                if (!radius) {
                    const auto frame = cover.project(proposal);
                    emit(frame, cover.short_frame_on_sensor(frame), offset);
                    continue;
                }
                cv::Mat closest, on_sensor;
                cv::Point nearest;
                auto best = std::numeric_limits<std::int64_t>::max();
                for (const auto shift : offsets) {
                    const Cover translated(source, camera, capture_tolerance, channel_budget, shift, valid);
                    auto frame = translated.project(proposal);
                    const auto distance = std::llround(cv::norm(frame, proposal, cv::NORM_L2SQR));
                    if (distance < best) {
                        best = distance;
                        nearest = shift;
                        on_sensor = translated.short_frame_on_sensor(frame);
                        closest = std::move(frame);
                    }
                    if (best == 0)
                        break;
                }
                emit(closest, on_sensor, nearest, best);
            }
        } else {
            const int bits = exposure_argument(argv[7], 8);
            const int count = exposure_argument(argv[8], std::numeric_limits<int>::max());
            if (!count)
                throw std::invalid_argument("Choose a positive page size");
            const int width = 1 << bits;
            auto cell = cover.first_cell(width);
            if (continued) {
                const fs::path prior = argv[next_arg];
                std::ifstream stream(prior / "exposure-cover.json", std::ios::binary);
                const auto receipt = Json::parse(stream);
                const auto prior_source = read_image(prior / "observed.png");
                if (receipt.at("schema") != schema ||
                    receipt.at("configuration") != configuration || receipt.at("discard_bits") != bits ||
                    receipt.at("exhausted") != false || prior_source.size() != source.size() ||
                    cv::norm(prior_source, source, cv::NORM_INF) != 0)
                    throw std::invalid_argument("Previous page has a different observation or exposure model");
                if (mask_path) {
                    const auto prior_mask = read_image(prior / "sensor-mask.png", cv::IMREAD_GRAYSCALE);
                    if (prior_mask.size() != valid.size() || cv::norm(prior_mask, valid, cv::NORM_INF) != 0)
                        throw std::invalid_argument("Previous page has a different sensor mask");
                }
                cell = read_image(prior / "next-cell.png");
                cover.validate_cell(cell, width);
            }
            bool more = true;
            for (int page = 0; page < count && more; ++page) {
                const auto frame = cover.representative(cell, width);
                emit(frame, cover.short_frame_on_sensor(frame), offset);
                more = cover.advance_cell(cell, width);
            }
            if (more)
                write_image(directory / "next-cell.png", cell);
            report["discard_bits"] = bits;
            report["cover_radius_if_exhausted_gray"] = width - 1;
            report["continued"] = continued;
            report["exhausted"] = !more;
        }
        if (display_model)
            report["display"] = independent_display(directory, *display_model, source, display_candidates, display_capture);
        write_exposure_report(directory, report);
    });
}

fs::path publish(const fs::path &directory, const cv::Mat &cf, const cv::Mat &amd, const Result &r,
                 bool fit_duplicate, const std::vector<Route> &selection,
                 std::optional<size_t> compared_alternate = std::nullopt) {
    return publish_run(directory, [&](const fs::path &pending) {
        write_image(pending / "observed-luminance.png", r.observed_image);
        Json outputs = Json::array();
        for (Route route : selection) {
            const std::string stem = "candidate-" + std::to_string(outputs.size() + 1);
            const auto &values = route == Route::codeformer ? r.codeformer : r.amd;
            write_image(pending / (stem + ".png"), route == Route::codeformer ? cf : amd);
            Json entry{
                {"route", route_name(route)}, {"png", stem + ".png"}, {"replay_luminance_png", nullptr}};
            if (!values.replay_image.empty()) {
                const auto replay = stem + "-replay.png";
                write_image(pending / replay, values.replay_image);
                entry["replay_luminance_png"] = replay;
            }
            outputs.push_back(std::move(entry));
        }
        write_result(pending / "selection.json", r, fit_duplicate, selection, outputs, compared_alternate);
    });
}

fs::path mouth_variants(wchar_t **argv, int argc) {
    cv::setNumThreads(1);
    std::vector<double> openings;
    for (int arg = 5; arg < argc; ++arg) {
        const std::wstring value(argv[arg]);
        std::size_t used = 0;
        const double opening = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(opening) || opening <= 0. || opening > 1.)
            throw std::invalid_argument("Expected mouth openings in (0, 1].");
        if (std::find(openings.begin(), openings.end(), opening) == openings.end())
            openings.push_back(opening);
    }
    const auto photo = read_image(argv[3]);
    portrait_selection::Selector model(argv[2]);
    const auto variants = model.mouth_variants(photo, openings);
    return publish_run(argv[4], [&](const fs::path &pending) {
        Json outputs = Json::array();
        for (const auto &variant : variants) {
            const std::string filename = "candidate-" + std::to_string(outputs.size() + 1) + ".png";
            write_image(pending / filename, variant.image);
            outputs.push_back({{"requested_opening", variant.requested_opening},
                               {"output_opening", variant.output_opening}, {"png", filename}});
        }
        std::ofstream receipt(pending / "selection.json", std::ios::binary);
        receipt << Json{{"mode", "mouth-variants"}, {"outputs", std::move(outputs)}}.dump(2) << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not save mouth variant report");
    });
}

fs::path recombine_exposure_pair(const fs::path &directory, const portrait_selection::ShapeDescriptor &first,
                                 const portrait_selection::ShapeDescriptor &second) {
    using portrait_selection::ExposureRegion;
    return publish_run(directory, [&](const fs::path &pending) {
        Json variants = Json::object();
        for (const auto &[region, name] : std::array{std::pair{ExposureRegion::eyes, "eyes"},
                                                     std::pair{ExposureRegion::mouth, "mouth"}}) {
            const auto pair = portrait_selection::recombine_exposure(first, second, region);
            Json outputs = Json::array();
            if (std::string_view(pair.status) == "generated") {
                const std::string a = std::string(name) + "-first.png";
                const std::string b = std::string(name) + "-second.png";
                write_image(pending / a, pair.first);
                write_image(pending / b, pair.second);
                outputs = {a, b};
            }
            variants[name] = {{"status", pair.status}, {"pose_shift", pair.pose_shift}, {"context_error", pair.context_error},
                              {"ideal_mean_error", pair.ideal_mean_error}, {"saved_mean_error", pair.saved_mean_error},
                              {"saved_mean_rms", pair.saved_mean_rms}, {"changed_pixels", {pair.changed_first, pair.changed_second}},
                              {"outputs", std::move(outputs)}};
        }
        std::ofstream receipt(pending / "selection.json", std::ios::binary);
        receipt << Json{{"mode", "exposure-recombination"}, {"regions", std::move(variants)}}.dump(2) << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not save exposure recombination report");
    });
}

Json write_indexed_candidates(const fs::path &directory, const std::vector<cv::Mat> &portraits,
                              const std::vector<std::size_t> &indices) {
    Json outputs = Json::array();
    for (const auto index : indices) {
        const std::string filename = "candidate-" + std::to_string(outputs.size() + 1) + ".png";
        write_image(directory / filename, portraits[index]);
        outputs.push_back({{"input_index", index}, {"png", filename}});
    }
    return outputs;
}

class ShapeComparisons {
public:
    ShapeComparisons(const fs::path &model, const std::vector<cv::Mat> &portraits, bool record_checks = true)
        : model_(model), portraits_(portraits), descriptions_(portraits.size()), record_checks_(record_checks) {}

    bool different(std::size_t previous, std::size_t proposed) {
        if (!selector_)
            selector_.emplace(model_);
        for (const auto index : {previous, proposed}) {
            if (!descriptions_[index])
                descriptions_[index] = selector_->describe_shape(portraits_[index]);
        }
        const bool visible = portrait_selection::visibly_different(*descriptions_[previous], *descriptions_[proposed]);
        if (record_checks_)
            checks.push_back({{"previous", previous}, {"proposed", proposed}, {"visible", visible}});
        return visible;
    }

    Json checks = Json::array();

private:
    fs::path model_;
    const std::vector<cv::Mat> &portraits_;
    std::optional<portrait_selection::Selector> selector_;
    std::vector<std::optional<portrait_selection::ShapeDescriptor>> descriptions_;
    bool record_checks_;
};

Json independent_display(const fs::path& directory, const fs::path& model, const cv::Mat& source,
                         const std::vector<cv::Mat>& candidates,
                         const std::vector<portrait_selection::IndependentCaptureComparison>& capture) {
    ShapeComparisons comparisons(model, candidates);
    const auto visibly_different = [&](auto previous, auto proposed) { return comparisons.different(previous, proposed); };
    std::vector<portrait_selection::IndependentRepresentativeReplacement> choices;
    if (capture.empty()) {
        const auto choice = portrait_selection::prefer_independent_representative(source, candidates, visibly_different);
        if (choice)
            choices.push_back(*choice);
    } else {
        const auto evidence = portrait_selection::analyse_appearance_bank(source, candidates);
        choices = portrait_selection::prefer_joint_independent_representatives(evidence, capture, visibly_different);
    }
    Json report{{"outputs", Json::array()}, {"replacement", nullptr}, {"pair_checks", comparisons.checks}};
    const auto count = candidates.size() / 2;
    std::vector<bool> replaced(count);
    if (!capture.empty())
        report["replacements"] = Json::array();
    for (const auto& choice : choices) {
        replaced[choice.slot] = true;
        Json entry{{"slot", choice.slot}, {"distance", choice.distance},
            {"replay_before", choice.replay_before}, {"replay_after", choice.replay_after},
            {"detail_before", choice.detail_before}, {"detail_after", choice.detail_after}};
        if (capture.empty()) {
            report["replacement"] = std::move(entry);
        } else {
            const auto& c = capture[choice.slot];
            entry["evidence"] = choice.capture_replay_used ? "capture-replay" : "fitted-replay";
            entry["capture_before"] = {c.peak_before, c.channels_before};
            entry["capture_after"] = {c.peak_after, c.channels_after};
            report["replacements"].push_back(std::move(entry));
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto number = std::to_string(i + 1);
        const auto independent = "short-" + number + ".png";
        auto paired = independent;
        if (cv::norm(candidates[i], candidates[count + i], cv::NORM_INF) != 0) {
            paired = "paired-" + number + ".png";
            write_image(directory / paired, candidates[i]);
        }
        report["outputs"].push_back({{"slot", i}, {"primary", replaced[i] ? independent : paired},
            {"paired", paired}, {"independent", independent}});
    }
    return report;
}

fs::path inspect_appearance_bank(wchar_t **argv, int argc) {
    cv::setNumThreads(1);
    const std::wstring radius_text(argv[2]);
    std::size_t used = 0;
    const double radius = std::stod(radius_text, &used);
    if (used != radius_text.size() || !std::isfinite(radius) || radius <= 0. || radius > 2.)
        throw std::invalid_argument("Expected a radius in (0, 2]");
    const bool directed = std::wstring_view(argv[3]) == L"--directed";
    int model_index = directed ? 4 : 3;
    std::optional<std::size_t> swap_prefix;
    double replay_tolerance = 0.;
    if (model_index < argc && std::wstring_view(argv[model_index]) == L"--swap-prefix") {
        if (!directed || argc <= model_index + 2)
            throw std::invalid_argument("Swap inspection requires --directed, a prefix count and a replay tolerance");
        const std::wstring count(argv[model_index + 1]);
        if (count.empty() || !std::ranges::all_of(count, [](wchar_t c) { return c >= L'0' && c <= L'9'; }))
            throw std::invalid_argument("Expected a positive swap prefix count");
        swap_prefix = static_cast<std::size_t>(std::stoull(count));
        const std::wstring tolerance(argv[model_index + 2]);
        replay_tolerance = std::stod(tolerance, &used);
        if (used != tolerance.size() || !std::isfinite(replay_tolerance) ||
            replay_tolerance < 0. || replay_tolerance > 1.)
            throw std::invalid_argument("Expected a swap replay tolerance in [0, 1]");
        model_index += 3;
    }
    const int first_candidate = model_index + 3;
    if (argc <= first_candidate)
        throw std::invalid_argument("Expected a landmark model, source, output directory and candidates");
    if (swap_prefix && (*swap_prefix == 0 || *swap_prefix > static_cast<std::size_t>(argc - first_candidate)))
        throw std::invalid_argument("The swap prefix must be inside the candidate bank");
    const bool compare_landmarks = std::wstring_view(argv[model_index]) != L"--distance-only";
    if (directed && !compare_landmarks)
        throw std::invalid_argument("Directed comparison requires a landmark model");
    const auto source = read_image(argv[model_index + 1]);
    std::vector<cv::Mat> portraits;
    for (int i = first_candidate; i < argc; ++i)
        portraits.push_back(read_image(argv[i]));
    const auto evidence = portrait_selection::analyse_appearance_bank(source, portraits);
    ShapeComparisons landmarks(argv[model_index], portraits, false);
    std::vector<bool> possible_swaps(portraits.size());
    if (swap_prefix) {
        for (std::size_t removed = 1; removed < *swap_prefix; ++removed) {
            double best_replay = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < *swap_prefix; ++i)
                if (i != removed)
                    best_replay = std::min(best_replay, evidence.replay_errors[i]);
            const double detail = std::max(evidence.observed_detail, evidence.candidate_detail[removed]);
            for (std::size_t j = *swap_prefix; j < portraits.size(); ++j) {
                if (possible_swaps[j] || evidence.candidate_detail[j] < detail ||
                    evidence.replay_errors[j] > best_replay + replay_tolerance)
                    continue;
                bool separated = true;
                for (std::size_t i = 0; i < *swap_prefix; ++i) {
                    if (i != removed && evidence.distances[i][j] <= radius) {
                        separated = false;
                        break;
                    }
                }
                possible_swaps[j] = separated;
            }
        }
    }
    std::vector<std::vector<bool>> compatible(portraits.size(), std::vector<bool>(portraits.size()));
    for (std::size_t i = 0; i < swap_prefix.value_or(portraits.size()); ++i) {
        for (std::size_t j = i + 1; j < portraits.size(); ++j) {
            if (swap_prefix && (j < *swap_prefix || !possible_swaps[j]))
                continue;
            if (evidence.distances[i][j] <= radius)
                continue;
            compatible[i][j] = !compare_landmarks || landmarks.different(i, j);
            compatible[j][i] = directed ? landmarks.different(j, i) : compatible[i][j];
        }
    }
    return publish_run(argv[model_index + 2], [&](const fs::path &directory) {
        Json report = {
            {"radius", radius}, {"source_detail", evidence.observed_detail}, {"detail", evidence.candidate_detail},
            {"replay_errors", evidence.replay_errors}, {"distance", evidence.distances}, {"compatible", compatible},
            {"landmarks_enabled", compare_landmarks},
        };
        if (directed)
            report["directed_landmarks"] = true;
        if (swap_prefix) {
            report["swap_prefix"] = *swap_prefix;
            report["swap_replay_tolerance"] = replay_tolerance;
            report["possible_swaps"] = possible_swaps;
        }
        std::ofstream receipt(directory / "selection.json", std::ios::binary);
        receipt << report.dump() << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not save appearance bank evidence");
    });
}

fs::path extend_shape_cover(wchar_t **argv, int argc) {
    cv::setNumThreads(1);
    const auto parse = [](const wchar_t *argument) {
        const std::wstring text(argument);
        std::size_t used = 0;
        const double number = std::stod(text, &used);
        if (used != text.size())
            throw std::invalid_argument("Invalid shape extension parameter");
        return number;
    };
    const double radius = parse(argv[2]);
    const double tolerance = parse(argv[3]);
    const std::wstring text(argv[4]);
    std::size_t used = 0;
    const auto kept = std::stoull(text, &used);
    int source_index = 5;
    const bool expand = std::wstring_view(argv[source_index]) == L"--max-additions";
    std::size_t max_additions = 1;
    if (expand) {
        const std::wstring count(argv[source_index + 1]);
        if (count.empty() || !std::ranges::all_of(count, [](wchar_t c) { return c >= L'0' && c <= L'9'; }))
            throw std::invalid_argument("Expected a nonnegative maximum number of additions");
        max_additions = static_cast<std::size_t>(std::stoull(count));
        source_index += 2;
    }
    std::optional<double> close_radius;
    if (source_index < argc && std::wstring_view(argv[source_index]) == L"--close-separation") {
        if (!expand || source_index + 1 >= argc)
            throw std::invalid_argument("Close separation requires --max-additions and a smaller radius");
        close_radius = parse(argv[source_index + 1]);
        source_index += 2;
    }
    if (source_index >= argc)
        throw std::invalid_argument("Expected the source, output directory and at least one candidate");
    const bool compare_landmarks = std::wstring_view(argv[source_index]) == L"--landmarks";
    if (close_radius && !compare_landmarks)
        throw std::invalid_argument("Close separation requires bidirectional landmark checks");
    const int model_index = source_index + 1;
    if (compare_landmarks)
        source_index += 2;
    std::optional<fs::path> geometry_manifest;
    if (source_index < argc && std::wstring_view(argv[source_index]) == L"--geometry-controls") {
        if (!expand || !compare_landmarks || source_index + 1 >= argc)
            throw std::invalid_argument("Geometry controls require --max-additions, --landmarks and a manifest");
        geometry_manifest = argv[source_index + 1];
        source_index += 2;
    }
    const int first_candidate = source_index + 2;
    if (argc <= first_candidate)
        throw std::invalid_argument("Expected the source, output directory and at least one candidate");
    if (used != text.size() || kept == 0 || kept > static_cast<unsigned long long>(argc - first_candidate))
        throw std::invalid_argument("Expected a positive protected count within the candidate bank");
    const auto source = read_image(argv[source_index]);
    std::vector<cv::Mat> portraits;
    portraits.reserve(static_cast<std::size_t>(argc - first_candidate));
    for (int arg = first_candidate; arg < argc; ++arg)
        portraits.push_back(read_image(argv[arg]));
    std::vector<cv::Mat> geometry;
    if (geometry_manifest) {
        std::ifstream input(*geometry_manifest, std::ios::binary);
        if (!input)
            throw std::runtime_error("Could not open the geometry control manifest");
        const auto paths = Json::parse(input);
        if (!paths.is_array() || paths.size() != portraits.size())
            throw std::invalid_argument("Expected one geometry control image path per candidate");
        for (const auto& path : paths) {
            const auto utf8 = path.get<std::string>();
            const auto image = read_image(geometry_manifest->parent_path() / std::u8string(utf8.begin(), utf8.end()));
            if (image.size() != cv::Size(512, 512))
                throw std::invalid_argument("Expected geometry controls aligned to 512x512");
            geometry.push_back(image);
        }
    }
    const auto protected_count = static_cast<std::size_t>(kept);
    std::optional<ShapeComparisons> comparisons;
    std::optional<ShapeComparisons> geometry_comparisons;
    std::vector<std::vector<double>> geometry_distances;
    Json geometry_checks = Json::array();
    if (geometry_manifest) {
        geometry_comparisons.emplace(argv[model_index], geometry, false);
        geometry_distances = portrait_selection::measure_appearance_distances(geometry);
    }
    const auto independently_separated = [&](std::size_t previous, std::size_t proposed) {
        if (!geometry_comparisons)
            return true;
        const double distance = geometry_distances[previous][proposed];
        const bool sufficient_distance = distance > close_radius.value_or(radius);
        const bool landmarks_separated = sufficient_distance &&
            geometry_comparisons->different(previous, proposed) && geometry_comparisons->different(proposed, previous);
        std::optional<double> color_displacement;
        if (sufficient_distance && !landmarks_separated)
            color_displacement = portrait_selection::measure_color_displacement(geometry[previous], geometry[proposed]);
        constexpr double color_displacement_threshold = .152712;
        const bool separated = landmarks_separated || color_displacement.value_or(0.) > color_displacement_threshold;
        Json record{{"previous", previous}, {"proposed", proposed}, {"distance", distance}, {"separated", separated}};
        if (color_displacement)
            record["color_displacement"] = *color_displacement;
        geometry_checks.push_back(std::move(record));
        return separated;
    };
    std::function<bool(std::size_t, std::size_t)> compatible;
    std::optional<portrait_selection::CloseAppearanceCheck> close;
    if (expand && compare_landmarks) {
        comparisons.emplace(argv[model_index], portraits);
        compatible = [&](std::size_t previous, std::size_t proposed) {
            return comparisons->different(previous, proposed) && independently_separated(previous, proposed);
        };
        if (close_radius) {
            close.emplace(portrait_selection::CloseAppearanceCheck{*close_radius, [&](auto previous, auto proposed) {
                return compatible(previous, proposed) && comparisons->different(proposed, previous);
            }});
        }
    }
    auto chosen = portrait_selection::extend_appearances(source, portraits, protected_count, radius, tolerance,
                                                        max_additions, compatible, close);
    Json landmark_checks = Json::array();
    if (!expand && compare_landmarks && chosen.representatives.size() > protected_count) {
        portrait_selection::Selector selector(argv[model_index]);
        const auto &extra = portraits[chosen.representatives.back()];
        bool distinct = true;
        for (std::size_t i = 0; i < protected_count; ++i) {
            const bool visible = selector.select(source, portraits[i], extra).visible_shape_difference;
            landmark_checks.push_back(visible);
            distinct = distinct && visible;
        }
        if (!distinct)
            chosen.representatives.pop_back();
    }
    return publish_run(argv[source_index + 1], [&](const fs::path &pending) {
        Json report = {{"mode", "evidence-extension"}, {"radius", radius}, {"replay_tolerance", tolerance},
                             {"kept_count", kept}, {"replay_errors", chosen.replay_errors},
                             {"distance_to_protected", chosen.distances_to_kept},
                             {"landmarks_enabled", compare_landmarks}, {"landmark_checks", landmark_checks},
                             {"outputs", write_indexed_candidates(pending, portraits, chosen.representatives)}};
        if (expand) {
            report["max_additions"] = max_additions;
            report["pair_checks"] = comparisons ? comparisons->checks : Json::array();
        }
        if (close_radius) {
            report["close_separation"] = *close_radius;
            report["standard_count"] = chosen.standard_count;
        }
        if (geometry_manifest)
            report["geometry_control_checks"] = geometry_checks;
        std::ofstream receipt(pending / "selection.json", std::ios::binary);
        receipt << report.dump(2) << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not save evidence extension report");
    });
}

fs::path refine_representatives(wchar_t **argv, int argc) {
    cv::setNumThreads(1);
    const std::wstring count(argv[2]);
    if (count.empty() || !std::ranges::all_of(count, [](wchar_t c) { return c >= L'0' && c <= L'9'; }))
        throw std::invalid_argument("Expected a positive number of displayed candidates");
    const auto kept = static_cast<std::size_t>(std::stoull(count));
    const auto source = read_image(argv[4]);
    std::vector<cv::Mat> portraits;
    for (int arg = 6; arg < argc; ++arg)
        portraits.push_back(read_image(argv[arg]));
    ShapeComparisons comparisons(argv[3], portraits);
    const auto replacement = portrait_selection::refine_representative(source, portraits, kept,
        [&](auto previous, auto proposed) { return comparisons.different(previous, proposed); });
    std::vector<std::size_t> selected(kept);
    std::iota(selected.begin(), selected.end(), 0);
    Json improvement = nullptr;
    if (replacement) {
        selected[replacement->previous] = replacement->proposed;
        improvement = {{"previous", replacement->previous}, {"proposed", replacement->proposed},
                       {"distance", replacement->distance}, {"minimum_relative_gain", replacement->score},
                       {"replay_improvements", replacement->replay_improvements}};
    }
    return publish_run(argv[5], [&](const fs::path &pending) {
        const Json report = {{"mode", "representative-refinement"}, {"kept_count", kept},
                             {"replacement", improvement}, {"pair_checks", comparisons.checks},
                             {"outputs", write_indexed_candidates(pending, portraits, selected)}};
        std::ofstream receipt(pending / "selection.json", std::ios::binary);
        receipt << report.dump(2) << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not write representative refinement receipt");
    });
}

fs::path refine_clear_representatives(wchar_t **argv, int argc) {
    cv::setNumThreads(1);
    const auto read_count = [](const wchar_t* argument) {
        const std::wstring_view text(argument);
        if (text.empty() || !std::ranges::all_of(text, [](wchar_t c) { return c >= L'0' && c <= L'9'; }))
            throw std::invalid_argument("Expected unsigned representative and addition counts");
        return std::stoull(argument);
    };
    const auto kept = read_count(argv[2]), added = read_count(argv[3]);
    const auto count = static_cast<std::size_t>(argc - 7);
    if (kept == 0 || kept > count || added > count - kept)
        throw std::invalid_argument("Displayed counts exceed the candidate bank or omit its first representative");
    const auto source = read_image(argv[5]);
    std::vector<cv::Mat> portraits;
    portraits.reserve(count);
    for (int i = 7; i < argc; ++i)
        portraits.push_back(read_image(argv[i]));
    ShapeComparisons comparisons(argv[4], portraits);
    const auto replacement = portrait_selection::refine_clear_representative(
        source, portraits, static_cast<std::size_t>(kept), static_cast<std::size_t>(added),
        [&](auto previous, auto proposed) { return comparisons.different(previous, proposed); });
    std::vector<std::size_t> selected(static_cast<std::size_t>(kept + added));
    std::iota(selected.begin(), selected.end(), 0);
    Json outcome = nullptr;
    if (replacement) {
        selected[replacement->previous] = replacement->proposed;
        Json regional = Json::array();
        for (const auto gain : replacement->regional_gain)
            regional.push_back(gain ? Json(*gain) : Json(nullptr));
        outcome = {{"previous", replacement->previous}, {"proposed", replacement->proposed},
                   {"distance", replacement->distance}, {"clarity_gain", replacement->clarity_gain},
                   {"regional_gain", regional}, {"replay_deltas", replacement->replay_deltas},
                   {"replay_limits", replacement->replay_limits},
                   {"maximum_offset_change", replacement->maximum_offset_change}};
    }
    return publish_run(argv[6], [&](const fs::path &pending) {
        const Json report = {{"mode", "clarity-refinement"}, {"kept_count", kept}, {"added_count", added},
                             {"replacement", outcome}, {"pair_checks", comparisons.checks},
                             {"outputs", write_indexed_candidates(pending, portraits, selected)}};
        std::ofstream receipt(pending / "selection.json", std::ios::binary);
        receipt << report.dump(2) << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not write clarity refinement receipt");
    });
}

fs::path refine_exposure_representatives(const fs::path& manifest, const fs::path& output) {
    cv::setNumThreads(1);
    std::ifstream input(manifest, std::ios::binary);
    if (!input)
        throw std::runtime_error("Could not read exposure manifest");
    const auto job = Json::parse(input);
    const auto directory = manifest.parent_path();
    const auto path = [&directory](const Json& name) {
        const auto utf8 = name.get<std::string>();
        const fs::path picture(std::u8string(utf8.begin(), utf8.end()));
        return directory / picture;
    };
    const auto& baseline_paths = job.at("baseline");
    const auto& weights = job.at("shutter");
    const auto& count = job.at("displayed");
    if (!baseline_paths.is_array() || baseline_paths.size() != 4 || !weights.is_array() || weights.size() != 4 ||
        !count.is_number_unsigned() || !job.at("candidates").is_array() || !job.at("families").is_array())
        throw std::invalid_argument("Expected four baseline phases and weights, a displayed count, and arrays of candidates and families");

    std::array<cv::Mat, 4> baseline;
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        if (!weights.at(i).is_number())
            throw std::invalid_argument("Exposure weights must be numeric");
        baseline[i] = read_image(path(baseline_paths.at(i)));
    }
    const auto displayed = count.get<std::size_t>();
    std::vector<cv::Mat> portraits;
    for (const auto& name : job.at("candidates"))
        portraits.push_back(read_image(path(name)));
    std::vector<std::array<std::size_t, 4>> families;
    for (const auto& family : job.at("families")) {
        if (!family.is_array() || family.size() != 4 ||
            !std::ranges::all_of(family, [](const auto& member) { return member.is_number_unsigned(); }))
            throw std::invalid_argument("Expected four candidate indices in each exposure family");
        families.push_back(family.get<std::array<std::size_t, 4>>());
    }
    const auto source = read_image(path(job.at("source")));
    ShapeComparisons comparisons(path(job.at("landmarks")), portraits);
    const auto replacement = portrait_selection::refine_exposure_representative(
        source, portraits, displayed, baseline, weights.get<std::array<double, 4>>(), families,
        [&](auto old, auto revised) { return comparisons.different(old, revised); });

    std::vector<std::size_t> selected(displayed);
    std::iota(selected.begin(), selected.end(), 0);
    Json outcome = nullptr;
    if (replacement) {
        const auto& choice = replacement->choice;
        selected[choice.previous] = choice.proposed;
        Json regional = Json::array();
        for (const auto gain : choice.regional_gain)
            regional.push_back(gain ? Json(*gain) : Json(nullptr));
        outcome = {{"previous", choice.previous}, {"proposed", choice.proposed}, {"family", replacement->family},
                   {"distance", choice.distance}, {"clarity_gain", choice.clarity_gain}, {"regional_gain", regional},
                   {"baseline_replay", replacement->baseline_replay},
                   {"replay_deltas", choice.replay_deltas}, {"replay_limits", choice.replay_limits}};
    }
    return publish_run(output, [&](const fs::path& pending) {
        const Json report = {{"mode", "exposure-refinement"}, {"displayed_count", displayed},
                             {"replacement", outcome}, {"pair_checks", comparisons.checks},
                             {"outputs", write_indexed_candidates(pending, portraits, selected)}};
        std::ofstream receipt(pending / "selection.json", std::ios::binary);
        receipt << report.dump(2) << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not write exposure refinement receipt");
    });
}

fs::path cover_shapes(wchar_t **argv, int argc) {
    cv::setNumThreads(1);
    const std::wstring value(argv[2]);
    size_t used = 0;
    const double radius = std::stod(value, &used);
    if (used != value.size())
        throw std::invalid_argument("Invalid appearance cover radius");
    std::vector<cv::Mat> portraits;
    portraits.reserve(static_cast<size_t>(argc - 4));
    for (int arg = 4; arg < argc; ++arg)
        portraits.push_back(read_image(argv[arg]));
    const auto cover = portrait_selection::cover_appearances(portraits, radius);
    return publish_run(argv[3], [&](const fs::path &pending) {
        Json report = {
            {"mode", "shape-cover"}, {"radius", radius}, {"nearest_input_index", cover.nearest},
            {"measured_distance", cover.distances}, {"outputs", write_indexed_candidates(pending, portraits, cover.representatives)},
        };
        std::ofstream receipt(pending / "selection.json", std::ios::binary);
        receipt << report.dump(2) << '\n';
        receipt.close();
        if (!receipt)
            throw std::runtime_error("Could not save shape cover report");
    });
}

enum class ReplayChoice { primary, distinct_pair, replacement };

ReplayChoice choose_by_replay(const Result &result) {
    if (result.amd.clarity_relative_to_input < 1.20)
        return ReplayChoice::primary;
    if (result.duplicate_eligible && result.amd_fraction.value_or(0.) > .50 &&
        result.amd.replay_error && result.codeformer.replay_error &&
        *result.amd.replay_error <= *result.codeformer.replay_error) {
        // Extra band-pass energy can come from screen texture returning in the alternate.
        return result.relative_clarity <= 1.40 ? ReplayChoice::replacement : ReplayChoice::primary;
    }
    return result.original_display.size() == 2 ? ReplayChoice::distinct_pair : ReplayChoice::primary;
}

fs::path select_by_replay(wchar_t **argv, int argc) {
    cv::setNumThreads(1);
    portrait_selection::Selector selector(argv[2]);
    const auto source = read_image(argv[3]);
    const auto primary = read_image(argv[4]);
    struct Alternate {
        size_t index;
        cv::Mat image;
        Result result;
        ReplayChoice choice;
    };
    std::optional<Alternate> best;
    for (int arg = 6; arg < argc; ++arg) {
        auto image = read_image(argv[arg]);
        auto result = selector.select(source, primary, image);
        const auto choice = choose_by_replay(result);
        const bool better_replay = best && choice == best->choice && choice != ReplayChoice::primary &&
                                   result.amd.replay_error < best->result.amd.replay_error;
        if (!best || choice > best->choice || better_replay)
            best = Alternate{static_cast<size_t>(arg - 5), std::move(image), std::move(result), choice};
    }
    const auto &alternate = best.value();
    std::vector<Route> selection{Route::codeformer};
    if (alternate.choice == ReplayChoice::replacement)
        selection.front() = Route::amd;
    else if (alternate.choice == ReplayChoice::distinct_pair)
        selection.push_back(Route::amd);
    return publish(argv[5], primary, alternate.image, alternate.result, true, selection, alternate.index);
}

fs::path transfer_guide(const fs::path &destination, const cv::Mat &donor, const cv::Mat &guide) {
    const auto transfer = portrait_selection::transfer_guided_detail(donor, guide);
    return publish_run(destination, [&](const fs::path &pending) {
        write_image(pending / "warped.png", transfer.warped);
        write_image(pending / "adjusted.png", transfer.adjusted);
        const Json rating = {{"warped", "warped.png"}, {"adjusted", "adjusted.png"},
                             {"cycle_support", transfer.cycle_support},
                             {"contrast_support", transfer.contrast_support},
                             {"peak_displacement", transfer.peak_displacement}};
        std::ofstream out(pending / "transfer.json", std::ios::binary);
        out << rating.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Cannot write the detail transfer report");
    });
}

Json rank_source_evidence(wchar_t** argv) {
    std::ifstream config(fs::path(argv[2]), std::ios::binary);
    if (!config)
        throw std::runtime_error("Could not read source ranking coefficients");
    const auto job = Json::parse(config);
    using Coefficients = std::array<double, portrait_selection::source_evidence_dimensions>;
    const auto read_coefficients = [](const Json& values) {
        if (!values.is_array() || values.size() != portrait_selection::source_evidence_dimensions ||
            !std::ranges::all_of(values, [](const auto& item) { return item.is_number(); }))
            throw std::invalid_argument("Expected 72 numeric values in each source ranking array");
        return values.get<Coefficients>();
    };
    const portrait_selection::SourceEvidenceModel model{
        read_coefficients(job.at("scale")), read_coefficients(job.at("coefficients"))};
    const auto source = read_image(argv[3]);
    std::array<cv::Mat, 4> candidates, prior;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        candidates[i] = read_image(argv[4 + i]);
        prior[i] = read_image(argv[8 + i]);
    }
    const auto scores = portrait_selection::rank_source_evidence(source, candidates, prior, model);
    std::array<std::size_t, 4> order{0, 1, 2, 3};
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return scores[a] > scores[b]; });
    return {{"schema", "portrait-source-evidence-v1"}, {"scores", scores}, {"order", order}};
}

void print_output_path(const fs::path &path) {
    const auto utf8 = fs::absolute(path).u8string();
    std::cout.write(reinterpret_cast<const char *>(utf8.data()), utf8.size()) << std::endl;
}
fs::path bounded_exposure(wchar_t **argv) {
    cv::setNumThreads(1);
    const fs::path seed_directory=argv[6];
    std::array<portrait_selection::ExposureFrames,2> seed_families;
    for (std::size_t i=0; i<seed_families.size(); ++i)
        for (std::size_t j=0; j<seed_families[i].size(); ++j)
            seed_families[i][j]=read_image(seed_directory/("candidate-"+std::to_string(i*4+j+1)+".png"));
    const std::array<cv::Mat,2> anchors{read_image(argv[4]),read_image(argv[5])};
    const auto groups=portrait_selection::learned_exposure_directions(argv[2],read_image(argv[3]),anchors,seed_families);
    return publish_run(argv[7],[&](const fs::path& pending) {
        Json expanded=Json::array();
        for (std::size_t i=0; i<groups.size(); ++i) {
            const auto& g=groups[i];
            Json inputs=Json::array();
            for (std::size_t j=0; j<g.fitted_states.size(); ++j) {
                const auto name="anchor-"+std::to_string(i+1)+"-state-"+std::to_string(j+1)+".png";
                write_image(pending/name,g.fitted_states[j]);
                inputs.push_back(name);
            }
            Json images=Json::array();
            for (std::size_t j=0; j<g.candidates.size(); ++j) {
                const auto& c=g.candidates[j];
                const auto filename="anchor-"+std::to_string(i+1)+"-candidate-"+std::to_string(j+1)+".png";
                write_image(pending/filename,c.image);
                images.push_back({{"png",filename},{"region",c.region+1},{"axis",c.axis+1},
                                  {"sign",c.sign},{"phase",1+2*c.phase},{"max_light_error",c.peak_light_error}});
            }
            expanded.push_back({{"seed_family",g.seed_family+1},{"weights_in_sixteenths",g.weight_units},
                                {"initial_replay",g.initial_replay},{"fitted_replay",g.fitted_replay},
                                {"seed_spread",g.seed_spread},{"eligible",g.eligible},{"fitted_states",std::move(inputs)},
                                {"outputs",std::move(images)}});
        }
        std::ofstream report(pending/"directions.json",std::ios::binary);
        report << Json{{"mode","bounded-exposure-directions"},{"groups",std::move(expanded)}}.dump(2) << '\n';
        report.close();
        if (!report)
            throw std::runtime_error("Could not save learned exposure receipt");
    });
}

} // namespace

int wmain(int argc, wchar_t **argv) {
    try {
        constexpr auto usage =
            "PortraitCandidates.exe [--fit-duplicate | --texture-guard model.json] landmarks.onnx "
            "source.png "
            "codeformer.png amd.png output-directory [source2.png codeformer2.png amd2.png output2 ...]\n"
            "PortraitCandidates.exe --normalize-exposure model.json source.png output.png\n"
            "PortraitCandidates.exe --match-candidate-tone candidate.png guide.png output.png\n"
            "PortraitCandidates.exe --condition-candidate-tone scale candidate.png guide.png output.png\n"
            "PortraitCandidates.exe --bound-candidate-contrast range|edge observation.png center.png amplified.png output.png\n"
            "PortraitCandidates.exe --move-detail-band gain|compact|wide|crossed|tangent phase shapes.json candidate.png output.png\n"
            "PortraitCandidates.exe --calibrate-capture-color model.json source.png candidate.png output.png\n"
            "PortraitCandidates.exe --calibrate-capture-geometry model.json source.png first-guide.png "
            "second-guide.png candidate.png output.png\n"
            "PortraitCandidates.exe --cap-fine-band aligned.png max-rms output.png\n"
            "PortraitCandidates.exe --compose-local-donors weights.json baseline.png first.png second.png "
            "third.png output.png\n"
            "PortraitCandidates.exe --combine-detail-consensus first.png second.png third.png output.png\n"
            "PortraitCandidates.exe --fuse-regional-detail source.png mask.png initial.png baseline.png alternate.png opposite.png output.png\n"
            "PortraitCandidates.exe --enhance-directional-detail profile|strong source.png mask.png baseline.png output.png\n"
            "PortraitCandidates.exe --enhance-phase-detail coefficients.bin phase source.png mask.png baseline.png moment0.png moment1.png moment2.png moment3.png output.png\n"
            "PortraitCandidates.exe --mouth-variants landmarks.onnx aligned.png output-directory opening [opening2 ...]\n"
            "PortraitCandidates.exe --recombine-exposure landmarks.onnx first.png second.png output-directory [first2.png second2.png output2 ...]\n"
            "PortraitCandidates.exe --discrete-exposures observation.png shapes.json output-directory seed0.png seed1.png seed2.png seed3.png\n"
            "PortraitCandidates.exe --discrete-exposures observation.png shapes.json output-directory fixed0.png fixed1.png fixed2.png fixed3.png shifted0.png shifted1.png shifted2.png shifted3.png\n"
            "PortraitCandidates.exe --generate-discrete-exposures observation.png landmarks.onnx anchor.png motion-prior.json output-directory seed0.png seed1.png seed2.png seed3.png\n"
            "PortraitCandidates.exe --extend-shape-cover radius replay-tolerance kept-count [--max-additions count [--close-separation radius]] [--landmarks model.onnx [--geometry-controls manifest.json]] source.png output-directory candidate.png [more.png ...]\n"
            "PortraitCandidates.exe --refine-representatives kept-count landmarks.onnx source.png output-directory shown.png [more.png ...]\n"
            "PortraitCandidates.exe --refine-clear-representatives kept-count added-count landmarks.onnx source.png output-directory shown.png [more.png ...]\n"
            "PortraitCandidates.exe --refine-exposure-representatives manifest.json output-directory\n"
            "PortraitCandidates.exe --rank-source-evidence model.json source.png candidate0.png candidate1.png "
            "candidate2.png candidate3.png prior0.png prior1.png prior2.png prior3.png\n"
            "PortraitCandidates.exe --inspect-appearance-bank radius [--directed [--swap-prefix count replay-tolerance]] landmarks.onnx|--distance-only source.png output-directory candidate.png [more.png ...]\n"
            "PortraitCandidates.exe --transfer-guided-detail donor.png guide.png output-directory [donor2.png guide2.png output2 ...]\n"
            "PortraitCandidates.exe --bounded-exposure-directions dictionary.bin input.png anchor1.png anchor2.png seed-directory output-directory\n"
            "PortraitCandidates.exe --short-exposure-cover source.png output-directory short-weight long-weight companion-tolerance discard-bits count [--capture-error gray max-channels] [--short-offset dx dy] [--sensor-mask mask.png] [previous-run-directory]\n"
            "PortraitCandidates.exe --two-tap-cover source.png output-directory dx dy radius-gray maximum-candidates [--destripe]\n"
            "PortraitCandidates.exe --two-tap-contrasts source.png output-directory dx dy contrasts.json\n"
            "PortraitCandidates.exe --two-tap-blind source.png output-directory maximum-shift maximum-models\n"
            "PortraitCandidates.exe --weighted-two-tap source.png output-directory dx dy first-weight second-weight\n"
            "PortraitCandidates.exe --weighted-two-tap-blind source.png output-directory maximum-shift maximum-models first-weight second-weight\n"
            "PortraitCandidates.exe --box-motion source.png output-directory dx dy exposure-samples [guide.png | --guide-observation clean.png] [--capture-error-gray maximum] [--guide-error-gray maximum [--guide-mask mask.png]]\n"
            "PortraitCandidates.exe --box-motion-blind source.png output-directory maximum-step maximum-samples maximum-checked maximum-candidates [--guide-observation clean.png] [--capture-error-gray maximum]\n"
            "PortraitCandidates.exe --compound-motion source.png output-directory dx dy samples sigma-x target-gray guide.png guide-error-gray iterations [--sigma-y pixels] [--guide-mask mask.png] [--initial candidate.png]\n"
            "PortraitCandidates.exe --short-exposure-project source.png output-directory short-weight long-weight companion-tolerance [--capture-error gray max-channels] [--short-offset dx dy | --translation-radius pixels] [--sensor-mask mask.png] [--paired-display landmarks.onnx paired.json [--joint-display]] proposal.png [more.png ...]\n"
            "PortraitCandidates.exe --short-exposure-shared-project source.png mask.png output-directory each-short-weight long-weight companion-tolerance capture-tolerance max-channels [--retain-separation percent | --preserve-block-means side] base1 base2 base3 base4 proposal1 proposal2 proposal3 proposal4\n"
            "PortraitCandidates.exe --short-exposure-pair-project source.png output-directory each-short-weight long-weight companion-tolerance [--capture-error gray max-channels] first.png second.png [more-pairs ...]\n"
            "PortraitCandidates.exe --cover-shapes radius output-directory primary.png [candidate.png ...]\n"
            "PortraitCandidates.exe --select-by-replay landmarks.onnx source.png primary.png output-directory "
            "alternate.png [alternate2.png ...]";
        if (argc == 2 && std::wstring_view(argv[1]) == L"--help") {
            std::cout << usage << '\n';
            return 0;
        }
        const std::wstring_view option = argc > 1 ? argv[1] : L"";
        if (option == L"--enhance-phase-detail") {
            if (argc != 12)
                throw std::invalid_argument(usage);
            const std::wstring_view phase(argv[3]);
            if (phase.size() != 1 || phase[0] < L'0' || phase[0] > L'3')
                throw std::invalid_argument("Specify a phase from 0 to 3");
            cv::setNumThreads(1);
            const auto result = portrait_selection::enhance_phase_detail(argv[2], phase[0] - L'0',
                read_image(argv[4]), read_image(argv[5], cv::IMREAD_GRAYSCALE), read_image(argv[6]),
                {read_image(argv[7]), read_image(argv[8]), read_image(argv[9]), read_image(argv[10])});
            publish_new_image(argv[11], result);
            return 0;
        }
        if (option == L"--enhance-directional-detail") {
            if (argc != 7)
                throw std::invalid_argument(usage);
            const std::wstring_view profile = argv[2];
            if (profile != L"profile" && profile != L"strong")
                throw std::invalid_argument("Specify profile or strong for directional detail");
            const auto strength = profile == L"strong" ? portrait_selection::DirectionalStrength::strong
                                                        : portrait_selection::DirectionalStrength::profile;
            cv::setNumThreads(1);
            const auto result = portrait_selection::enhance_directional_detail(
                read_image(argv[3]), read_image(argv[4], cv::IMREAD_GRAYSCALE), read_image(argv[5]), strength);
            publish_new_image(argv[6], result);
            return 0;
        }
        if (option == L"--fuse-regional-detail") {
            if (argc != 9)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            const auto result = portrait_selection::fuse_regional_detail(
                read_image(argv[2]), read_image(argv[3], cv::IMREAD_GRAYSCALE),
                read_image(argv[4]), read_image(argv[5]), read_image(argv[6]), read_image(argv[7]));
            publish_new_image(argv[8], result);
            return 0;
        }
        if (option == L"--short-exposure-shared-project") {
            if (argc != 18 && argc != 20)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(short_exposure_shared(argv, argc));
            return 0;
        }
        if (option == L"--two-tap-cover") {
            const bool suppress = argc == 9 && std::wstring_view(argv[8]) == L"--destripe";
            if (argc != 8 && !suppress)
                throw std::invalid_argument(usage);
            print_output_path(two_tap_cover(argv, suppress));
            return 0;
        }
        if (option == L"--two-tap-blind") {
            if (argc != 6)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(two_tap_blind(argv));
            return 0;
        }
        if (option == L"--weighted-two-tap" || option == L"--weighted-two-tap-blind") {
            if (argc != 8)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(option == L"--weighted-two-tap" ? weighted_two_tap(argv) : two_tap_blind(argv, true));
            return 0;
        }
        if (option == L"--box-motion" || option == L"--box-motion-blind") {
            if (argc < (option == L"--box-motion" ? 7 : 8))
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(option == L"--box-motion" ? box_motion(argc, argv) : box_motion_blind(argc, argv));
            return 0;
        }
        if (option == L"--compound-motion") {
            if (argc < 12)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(compound_motion(argc, argv));
            return 0;
        }
        if (option == L"--two-tap-contrasts") {
            if (argc != 7)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(two_tap_contrasts(argv));
            return 0;
        }
        if (option == L"--short-exposure-pair-project") {
            if (argc < 9)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(short_exposure_pair(argv, argc));
            return 0;
        }
        if (option == L"--short-exposure-cover" || option == L"--short-exposure-project") {
            const bool project = option == L"--short-exposure-project";
            if (argc < (project ? 8 : 9))
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(short_exposure(argv, argc, project));
            return 0;
        }
        if (option == L"--extend-shape-cover") {
            if (argc < 8)
                throw std::invalid_argument(usage);
            print_output_path(extend_shape_cover(argv, argc));
            return 0;
        }
        if (option == L"--refine-representatives") {
            if (argc < 7)
                throw std::invalid_argument(usage);
            print_output_path(refine_representatives(argv, argc));
            return 0;
        }
        if (option == L"--refine-clear-representatives") {
            if (argc < 8)
                throw std::invalid_argument(usage);
            print_output_path(refine_clear_representatives(argv, argc));
            return 0;
        }
        if (option == L"--refine-exposure-representatives") {
            if (argc != 4)
                throw std::invalid_argument(usage);
            print_output_path(refine_exposure_representatives(argv[2], argv[3]));
            return 0;
        }
        if (option == L"--rank-source-evidence") {
            if (argc != 12)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            std::cout << rank_source_evidence(argv).dump() << '\n';
            return 0;
        }
        if (option == L"--inspect-appearance-bank") {
            if (argc < 7)
                throw std::invalid_argument(usage);
            print_output_path(inspect_appearance_bank(argv, argc));
            return 0;
        }
        if (option == L"--mouth-variants") {
            if (argc < 6)
                throw std::invalid_argument(usage);
            print_output_path(mouth_variants(argv, argc));
            return 0;
        }
        if (option == L"--discrete-exposures") {
            if (argc != 9 && argc != 13)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(enumerate_discrete_exposures(argv, argc == 9));
            return 0;
        }
        if (option == L"--generate-discrete-exposures") {
            if (argc != 11)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            print_output_path(generate_discrete_exposures(argv));
            return 0;
        }
        if (option == L"--recombine-exposure") {
            if (argc < 6 || (argc - 3) % 3 != 0)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            portrait_selection::Selector model(argv[2]);
            for (int i = 3; i < argc; i += 3) {
                const auto first = model.describe_shape(read_image(argv[i]));
                const auto second = model.describe_shape(read_image(argv[i + 1]));
                print_output_path(recombine_exposure_pair(argv[i + 2], first, second));
            }
            return 0;
        }
        if (option == L"--transfer-guided-detail") {
            if (argc < 5 || (argc - 2) % 3 != 0)
                throw std::invalid_argument(usage);
            cv::setNumThreads(1);
            for (int i = 2; i < argc; i += 3)
                print_output_path(transfer_guide(argv[i + 2], read_image(argv[i]), read_image(argv[i + 1])));
            return 0;
        }
        if (option == L"--bounded-exposure-directions") {
            if (argc != 8)
                throw std::invalid_argument(usage);
            print_output_path(bounded_exposure(argv));
            return 0;
        }
        if (option == L"--cover-shapes") {
            if (argc < 5)
                throw std::invalid_argument(usage);
            print_output_path(cover_shapes(argv, argc));
            return 0;
        }
        if (option == L"--select-by-replay") {
            if (argc < 7)
                throw std::invalid_argument(usage);
            print_output_path(select_by_replay(argv, argc));
            return 0;
        }
        if (option == L"--cap-fine-band") {
            if (argc != 5)
                throw std::invalid_argument(usage);
            const fs::path output(argv[4]);
            if (fs::exists(output))
                throw std::invalid_argument("Fine band output must be a new path");
            const std::wstring value(argv[3]);
            size_t used = 0;
            const double maximum = std::stod(value, &used);
            if (used != value.size())
                throw std::invalid_argument("Invalid fine band limit");
            cv::setNumThreads(1);
            const auto limited = portrait_selection::cap_fine_band(read_image(argv[2]), maximum);
            publish_new_image(output, limited.image);
            std::cout << Json{{"target_rms", maximum}, {"output_rms", limited.rms}, {"reached", limited.reached}}.dump()
                      << '\n';
            return 0;
        }
        if (option == L"--compose-local-donors") {
            if (argc != 8)
                throw std::invalid_argument(usage);
            const fs::path output(argv[7]);
            if (fs::exists(output))
                throw std::invalid_argument("Local donor output must be a new path");
            cv::setNumThreads(1);
            const auto weights = read_donor_weights(argv[2]);
            const auto baseline = read_image(argv[3]);
            const std::array donors{read_image(argv[4]), read_image(argv[5]), read_image(argv[6])};
            publish_new_image(output, compose_local_donors(baseline, donors, weights));
            return 0;
        }
        if (option == L"--combine-detail-consensus") {
            if (argc != 6)
                throw std::invalid_argument(usage);
            const fs::path output(argv[5]);
            if (fs::exists(output))
                throw std::invalid_argument("Consensus output must be a new path");
            cv::setNumThreads(1);
            const std::array candidates{read_image(argv[2]), read_image(argv[3]), read_image(argv[4])};
            publish_new_image(output, combine_detail_consensus(candidates));
            return 0;
        }
        if (option == L"--condition-candidate-tone") {
            if (argc != 6)
                throw std::invalid_argument(usage);
            const std::wstring parameter(argv[2]);
            std::size_t used = 0;
            const double scale = std::stod(parameter, &used);
            if (used != parameter.size())
                throw std::invalid_argument("Invalid tone conditioning scale");
            const fs::path output(argv[5]);
            if (fs::exists(output))
                throw std::invalid_argument("Conditioned output must be a new path");
            cv::setNumThreads(1);
            const auto candidate = read_image(argv[3]);
            const auto guide = read_image(argv[4]);
            publish_new_image(output, portrait_selection::condition_candidate_tone(candidate, guide, scale));
            return 0;
        }
        if (option == L"--bound-candidate-contrast") {
            if (argc != 7)
                throw std::invalid_argument(usage);
            const std::wstring method(argv[2]);
            if (method != L"range" && method != L"edge")
                throw std::invalid_argument("Contrast mode must be range or edge");
            const fs::path output(argv[6]);
            if (fs::exists(output))
                throw std::invalid_argument("Bounded contrast output must be a new path");
            const auto mode = method == L"range" ? portrait_selection::LocalContrastMode::Range
                                                   : portrait_selection::LocalContrastMode::Edge;
            cv::setNumThreads(1);
            const auto observation = read_image(argv[3]);
            const auto center = read_image(argv[4]);
            const auto amplified = read_image(argv[5]);
            publish_new_image(output, portrait_selection::constrain_candidate_contrast(observation, center, amplified, mode));
            return 0;
        }
        if (option == L"--move-detail-band") {
            if (argc != 7)
                throw std::invalid_argument(usage);
            using Mode = portrait_selection::BandMotion;
            const std::array<std::pair<std::wstring_view, Mode>, 5> modes{{
                {L"gain", Mode::Gain}, {L"compact", Mode::Compact}, {L"wide", Mode::Wide},
                {L"crossed", Mode::Crossed}, {L"tangent", Mode::Tangent},
            }};
            const auto match = std::find_if(modes.begin(), modes.end(), [&](const auto& entry) { return entry.first == argv[2]; });
            if (match == modes.end())
                throw std::invalid_argument("Invalid detail band motion mode");
            const std::wstring phase_value(argv[3]);
            size_t consumed = 0;
            const int phase = std::stoi(phase_value, &consumed);
            if (phase_value.size() != consumed || phase < 0 || phase > 3)
                throw std::invalid_argument("Detail band phase must be 0 through 3");
            const fs::path output(argv[6]);
            if (fs::exists(output))
                throw std::invalid_argument("Detail band output must be a new path");
            std::ifstream shape_stream(fs::path(argv[4]), std::ios::binary);
            if (!shape_stream)
                throw std::invalid_argument("Unable to open detail band shape file");
            const auto geometry = Json::parse(shape_stream);
            const auto observed = parse_landmarks(geometry.at("raw"));
            const auto anchor = parse_landmarks(geometry.at("first"));
            cv::setNumThreads(1);
            const auto candidate = read_image(argv[5]);
            publish_new_image(output, portrait_selection::move_detail_band(candidate, observed, anchor, match->second, phase));
            return 0;
        }
        if (option == L"--match-candidate-tone") {
            if (argc != 5)
                throw std::invalid_argument(usage);
            const fs::path output(argv[4]);
            if (fs::exists(output))
                throw std::invalid_argument("Tone-matched output must be a new path");
            cv::setNumThreads(1);
            const auto candidate = read_image(argv[2]);
            const auto guide = read_image(argv[3]);
            publish_new_image(output, portrait_selection::match_candidate_tone(candidate, guide));
            return 0;
        }
        if (option == L"--calibrate-capture-color") {
            if (argc != 6)
                throw std::invalid_argument(usage);
            const fs::path output(argv[5]);
            if (fs::exists(output))
                throw std::invalid_argument("Color calibration output must be a new path");
            cv::setNumThreads(1);
            const auto source = read_image(argv[3]);
            const auto candidate = read_image(argv[4]);
            const auto result = portrait_selection::calibrate_capture_color(source, candidate, argv[2]);
            publish_new_image(output, result.image);
            std::cout << Json{{"log_gain_blue_red", result.log_gain_blue_red}}.dump() << '\n';
            return 0;
        }
        if (option == L"--calibrate-capture-geometry") {
            if (argc != 8)
                throw std::invalid_argument(usage);
            const fs::path output(argv[7]);
            if (fs::exists(output))
                throw std::invalid_argument("Geometry calibration output must be a new path");
            cv::setNumThreads(1);
            const std::array observations{read_image(argv[3]), read_image(argv[4]), read_image(argv[5])};
            const auto candidate = read_image(argv[6]);
            publish_new_image(output, portrait_selection::calibrate_capture_geometry(observations, candidate, argv[2]));
            return 0;
        }
        if (option == L"--normalize-exposure") {
            if (argc != 5)
                throw std::invalid_argument(usage);
            const fs::path output(argv[4]);
            if (fs::exists(output))
                throw std::invalid_argument("Exposure output must be a new path");
            cv::setNumThreads(1);
            const auto result = portrait_selection::normalize_exposure(read_image(argv[3]), argv[2]);
            publish_new_image(output, result.image);
            std::cout << Json{{"applied", result.applied}, {"gain_bgr", result.gain_bgr},
                              {"black_level", result.black_level}, {"evidence", result.evidence},
                              {"recovered_grid", result.recovered_grid}}.dump() << '\n';
            return 0;
        }
        const bool protect = option == L"--texture-guard";
        const bool fit_duplicate = protect || option == L"--fit-duplicate";
        const int model_arg = protect ? 3 : (fit_duplicate ? 2 : 1);
        const int first_sample = model_arg + 1;
        if (argc - first_sample < 4 || (argc - first_sample) % 4 != 0)
            throw std::invalid_argument(usage);
        cv::setNumThreads(1);
        const auto guard = protect ? std::optional(read_guard(argv[2])) : std::nullopt;
        portrait_selection::Selector select(argv[model_arg]);
        for (int i = first_sample; i < argc; i += 4) {
            const auto source = read_image(argv[i]);
            const auto cf = read_image(argv[i + 1]);
            const auto amd = read_image(argv[i + 2]);
            const Result result = select.select(source, cf, amd, guard ? &*guard : nullptr);
            print_output_path(publish(argv[i + 3], cf, amd, result, fit_duplicate, result.selected(fit_duplicate)));
        }
        return 0;
    } catch (std::exception const &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
