#include <openvino/openvino.hpp>
#include <openvino/frontend/onnx/extension/conversion.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/deformable_convolution.hpp>
#include <openvino/op/reshape.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "exposure_quantiles.h"
#include "exposure_contrast.h"
#include "sharp_views.h"
#include "observation_window.h"
#include "motion_guide.h"
#include "structure_bank.h"
#include "../portrait_candidates/short_exposure.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
namespace {

// The exporter supplies the ONNX DeformConv ordering and zero bias when
// the author checkpoint has no bias. Match padded bilinear sampling at edges.
ov::OutputVector convertDeformableConvolution(const ov::frontend::NodeContext& node) {
    if (node.get_input_size() != 5 || node.get_attribute<int64_t>("group", 1) != 1 ||
        node.get_attribute<int64_t>("offset_group", 1) != 1 ||
        node.get_attribute<std::vector<int64_t>>("strides") != std::vector<int64_t>{1, 1} ||
        node.get_attribute<std::vector<int64_t>>("dilations") != std::vector<int64_t>{1, 1} ||
        node.get_attribute<std::vector<int64_t>>("pads") != std::vector<int64_t>{1, 1, 1, 1}) {
        throw std::invalid_argument("Unexpected deformable convolution contract.");
    }
    auto features = std::make_shared<ov::op::v8::DeformableConvolution>(
        node.get_input(0), node.get_input(2), node.get_input(1), node.get_input(4),
        ov::Strides{1, 1}, ov::CoordinateDiff{1, 1}, ov::CoordinateDiff{1, 1},
        ov::Strides{1, 1}, ov::op::PadType::EXPLICIT, 1, 1, true);
    auto shape = ov::op::v0::Constant::create(ov::element::i64, {4}, {1, -1, 1, 1});
    auto bias = std::make_shared<ov::op::v1::Reshape>(node.get_input(3), shape, false);
    return {std::make_shared<ov::op::v1::Add>(features, bias)};
}

cv::Mat readPortrait(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot read the input image.");
    const std::vector<unsigned char> data{std::istreambuf_iterator<char>(file), {}};
    cv::Mat image = cv::imdecode(data, cv::IMREAD_COLOR);
    if (image.size() != cv::Size(512, 512))
        throw std::invalid_argument("An aligned 512x512 portrait is required.");
    return image;
}

void writeImage(const fs::path& path, const cv::Mat& image) {
    std::vector<unsigned char> png;
    if (!cv::imencode(".png", image, png))
        throw std::runtime_error("Cannot encode the candidate image.");
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    file.close();
    if (!file)
        throw std::runtime_error("Cannot save the candidate image.");
}

std::vector<float> moments(int argc, wchar_t** argv) {
    if (argc == 5)
        return {0.f, .5f, 1.f};
    std::vector<float> results;
    for (int i = 5; i < argc; ++i) {
        const std::wstring text(argv[i]);
        std::size_t used{};
        const float value = std::stof(text, &used);
        if (used != text.size() || !std::isfinite(value) || value < 0.f || value > 1.f)
            throw std::invalid_argument("Each moment must be in [0, 1].");
        if (std::find(results.begin(), results.end(), value) == results.end())
            results.push_back(value);
    }
    return results;
}

ov::CompiledModel compileFloatGraph(ov::Core& core, const std::string& device, const fs::path& graph) {
    auto parameters = ov::AnyMap{ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                                 ov::hint::inference_precision(ov::element::f32)};
    if (device == "CPU") parameters.emplace(ov::inference_num_threads.name(), 3);
    auto compiled = core.compile_model(graph.wstring(), device, parameters);
    const auto devices = compiled.get_property(ov::execution_devices);
    if (devices.empty() || !std::ranges::all_of(devices, [&](const std::string& d) { return d.starts_with(device); }) ||
        compiled.inputs().size() != 1 || compiled.outputs().size() != 1 ||
        compiled.input().get_element_type() != ov::element::f32 || compiled.output().get_element_type() != ov::element::f32) {
        throw std::runtime_error("The compiled portrait graph or execution device differs from the requested contract.");
    }
    return compiled;
}

ov::CompiledModel compilePortraitGraph(ov::Core& core, const std::string& device, const fs::path& graph,
                                       const ov::Shape& input, const ov::Shape& output) {
    auto compiled = compileFloatGraph(core, device, graph);
    if (compiled.input().get_shape() != input || compiled.output().get_shape() != output)
        throw std::runtime_error("Unexpected portrait graph dimensions.");
    return compiled;
}

template <class Write>
void publishPortraits(const fs::path& output, std::size_t count, Write write) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path pending = output;
    pending += L".pending-" + std::to_wstring(stamp);
    if (fs::exists(output) || !fs::create_directory(pending))
        throw std::runtime_error("Use a new destination inside an existing directory.");
    const auto name = [](std::size_t index) { return "candidate-" + std::to_string(index + 1) + ".png"; };
    try {
        for (std::size_t index = 0; index < count; ++index)
            write(pending / name(index), index);
        fs::rename(pending, output);
    } catch (...) {
        std::error_code ignored;
        for (std::size_t i = 0; i < count; ++i)
            fs::remove(pending / name(i), ignored);
        fs::remove(pending, ignored);
        throw;
    }
}

cv::Mat rgbBlob(const cv::Mat& portrait, int side) {
    cv::Mat reduced;
    cv::resize(portrait, reduced, {side, side}, 0, 0, cv::INTER_AREA);
    return cv::dnn::blobFromImage(reduced, 1. / 255.0, {side, side}, {}, true);
}

cv::Mat bgr(const float* rgb, int side) {
    const auto plane = static_cast<std::size_t>(side) * side;
    // OpenCV's plane headers borrow this read-only input for the merge.
    auto* pixels = const_cast<float*>(rgb);
    const std::array<cv::Mat, 3> planes{{{side, side, CV_32F, pixels + 2 * plane},
                                        {side, side, CV_32F, pixels + plane}, {side, side, CV_32F, pixels}}};
    cv::Mat out;
    cv::merge(planes.data(), planes.size(), out);
    return out;
}

constexpr int seed_side = 240;
constexpr std::size_t seed_plane = seed_side * seed_side;

struct SequenceConditioning {
    cv::Mat observation;
    std::vector<float> frames;
};

struct Refinement {
    int side;
    std::string device;
    ov::CompiledModel model;
    ov::InferRequest request;
};

SequenceConditioning sequenceConditioning(ov::InferRequest& seed_session, const cv::Mat& portrait,
                                          bool clamp_pixels = true) {
    const cv::Mat tensor = rgbBlob(portrait, seed_side);
    std::copy_n(tensor.ptr<float>(), 3 * seed_plane, seed_session.get_input_tensor().data<float>());
    seed_session.infer();
    const auto raw_seeds = seed_session.get_output_tensor();
    const auto* raw_values = raw_seeds.data<const float>();
    if (!std::all_of(raw_values, raw_values + raw_seeds.get_size(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("The sequence graph returned non-finite pixels.");
    std::vector<float> seed_values(raw_values, raw_values + raw_seeds.get_size());
    if (clamp_pixels)
        for (auto& pixel : seed_values) pixel = std::clamp(pixel, 0.f, 1.f);
    return {tensor, std::move(seed_values)};
}

std::vector<float> prepareRefinement(Refinement& refinement, const cv::Mat& portrait,
                                     const SequenceConditioning& conditioning) {
    const int side = refinement.side;
    const auto plane = static_cast<std::size_t>(side) * side;
    const bool original_resolution = side == portrait.rows;
    const auto resize_planes = [&](const float* source, float* target) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const cv::Mat image(seed_side, seed_side, CV_32F, const_cast<float*>(source + channel * seed_plane));
            cv::Mat reduced(side, side, CV_32F, target + channel * plane);
            cv::resize(image, reduced, {side, side}, 0, 0, original_resolution ? cv::INTER_CUBIC : cv::INTER_AREA);
            if (original_resolution) {
                cv::Mat bytes;
                reduced.convertTo(bytes, CV_8U, 255.0);
                bytes.convertTo(reduced, CV_32F, 1. / 255.);
            }
        }
    };
    std::vector<float> reduced(21 * plane);
    for (std::size_t phase = 0; phase < 7; ++phase)
        resize_planes(conditioning.frames.data() + phase * 3 * seed_plane, reduced.data() + phase * 3 * plane);
    auto* packed = refinement.request.get_input_tensor().data<float>();
    if (original_resolution) {
        const cv::Mat full_observation = rgbBlob(portrait, side);
        std::copy_n(full_observation.ptr<float>(), 3 * plane, packed);
    } else {
        resize_planes(conditioning.observation.ptr<float>(), packed);
    }
    for (std::size_t element = 0; element < 3 * plane; ++element) {
        float mean = 0.f, low = 1.f, high = 0.f;
        for (std::size_t phase = 0; phase < 7; ++phase) {
            const float value = reduced[element + phase * 3 * plane];
            mean += value;
            low = std::min(low, value);
            high = std::max(high, value);
        }
        packed[element + 6 * plane] = mean / 7.f;
        packed[element + 9 * plane] = high - low;
    }
    return reduced;
}

void renderRefinedSequence(ov::InferRequest& seed_request, std::vector<Refinement>& refinements,
                           const cv::Mat& portrait, const fs::path& output,
                           const std::vector<std::size_t>& positions) {
    const auto sequence = sequenceConditioning(seed_request, portrait);
    std::vector<float> reduced;
    publishPortraits(output, positions.size() * refinements.size(), [&](const fs::path& path, std::size_t index) {
        const auto head = index / positions.size();
        const auto step = index % positions.size();
        auto& refinement = refinements[head];
        if (step == 0)
            reduced = prepareRefinement(refinement, portrait, sequence);
        const auto started = std::chrono::steady_clock::now();
        const auto phase = positions[step];
        const int side = refinement.side;
        const auto plane = static_cast<std::size_t>(side) * side;
        auto* packed = refinement.request.get_input_tensor().data<float>();
        const auto* conditioning = reduced.data() + phase * 3 * plane;
        std::copy_n(conditioning, 3 * plane, packed + 3 * plane);
        std::fill_n(packed + 12 * plane, plane, std::abs(static_cast<int>(phase) - 3) / 3.f);
        refinement.request.infer();
        const auto prediction = refinement.request.get_output_tensor();
        auto* values = prediction.data<float>();
        if (!std::all_of(values, values + 3 * plane, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("The refinement graph returned non-finite pixels.");
        cv::Mat seed, patch, original;
        if (side == portrait.rows) {
            seed = bgr(conditioning, side);
            patch = bgr(values, side) - seed;
        } else {
            const cv::Mat delta = bgr(values, side) - bgr(conditioning, side);
            cv::resize(bgr(sequence.frames.data() + phase * 3 * seed_plane, seed_side), seed, portrait.size(), 0, 0,
                       cv::INTER_CUBIC);
            seed.convertTo(original, CV_8UC3, 255.0);
            original.convertTo(seed, CV_32FC3, 1. / 255.);
            cv::resize(delta, patch, portrait.size(), 0, 0, cv::INTER_CUBIC);
        }
        for (int y = 0; y < seed.rows; ++y) {
            auto* pixels = seed.ptr<cv::Vec3f>(y);
            const auto* edits = patch.ptr<cv::Vec3f>(y);
            const double dy = (y - 280.) / 207.;
            for (int x = 0; x < seed.cols; ++x) {
                const double dx = (x - 256.) / 189.;
                const float weight = static_cast<float>(std::clamp((1. - dx * dx - dy * dy) / .52, 0., 1.));
                pixels[x] += edits[x] * (weight * weight * (3.f - 2.f * weight));
            }
        }
        seed.convertTo(original, CV_8UC3, 255.0);
        writeImage(path, original);
        std::cout << path.filename().string() << " position=" << phase + 1 << " device=" << refinement.device;
        if (refinements.size() > 1)
            std::cout << " refinement=" << head + 1;
        std::cout << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << '\n';
    });
}

std::vector<std::size_t> sequencePositions(std::wstring_view requested) {
    std::vector<std::size_t> positions;
    for (;;) {
        const auto separator = requested.find(L',');
        const auto token = requested.substr(0, separator);
        if (token.size() != 1 || token.front() < L'1' || token.front() > L'7')
            throw std::invalid_argument("Expected comma-separated positions from 1 to 7.");
        const auto position = static_cast<std::size_t>(token.front() - L'1');
        if (std::find(positions.begin(), positions.end(), position) != positions.end())
            throw std::invalid_argument("Sequence positions must be unique.");
        positions.push_back(position);
        if (separator == std::wstring_view::npos)
            return positions;
        requested.remove_prefix(separator + 1);
    }
}

Refinement compileRefinement(ov::Core& core, const std::string& device, const fs::path& file) {
    auto model = compileFloatGraph(core, device, file);
    const auto input = model.input().get_shape();
    if (input != ov::Shape{1, 13, 192, 192} && input != ov::Shape{1, 13, 512, 512})
        throw std::invalid_argument("Expected a 192 or 512 pixel refinement graph with 13 input planes.");
    const auto side = input[2];
    if (model.output().get_shape() != ov::Shape{1, 3, side, side})
        throw std::invalid_argument("Expected an RGB refinement at the input resolution.");
    auto target = model.get_property(ov::execution_devices).front();
    auto request = model.create_infer_request();
    return {static_cast<int>(side), std::move(target), std::move(model), std::move(request)};
}

void refineSequence(const std::string& device, wchar_t** argv, int argc) {
    std::vector<fs::path> graphs{argv[4]};
    int first_pair = 5;
    while (first_pair < argc && std::wstring_view(argv[first_pair]) == L"--additional-refinement") {
        if (first_pair + 1 >= argc)
            throw std::invalid_argument("Expected the additional refinement graph.");
        graphs.emplace_back(argv[first_pair + 1]);
        first_pair += 2;
    }
    std::vector<std::size_t> positions{0, 2, 4, 6};
    if (first_pair < argc && std::wstring_view(argv[first_pair]) == L"--positions") {
        if (first_pair + 1 >= argc)
            throw std::invalid_argument("Expected at least one refinement position.");
        positions = sequencePositions(argv[first_pair + 1]);
        first_pair += 2;
    }
    if (argc < first_pair + 2)
        throw std::invalid_argument("Expected at least one portrait and output pair.");

    cv::setNumThreads(1);
    ov::Core core;
    auto seed_model = compilePortraitGraph(core, device, argv[3], {1, 3, seed_side, seed_side}, {1, 21, seed_side, seed_side});
    std::vector<Refinement> refinements;
    refinements.reserve(graphs.size());
    for (const auto& graph : graphs)
        refinements.push_back(compileRefinement(core, device, graph));

    auto seed_request = seed_model.create_infer_request();
    for (int arg = first_pair; arg < argc; arg += 2)
        renderRefinedSequence(seed_request, refinements, readPortrait(argv[arg]), argv[arg + 1], positions);
}

constexpr int pair_side = 192;
constexpr std::size_t pair_plane = pair_side * pair_side;
constexpr std::array<std::size_t, 4> pair_positions{0, 2, 4, 6};
using ExposurePairing = std::array<std::array<std::size_t, 2>, 2>;
constexpr std::array<ExposurePairing, 3> exposure_pairings{{
    {{{0, 3}, {1, 2}}},
    {{{0, 1}, {2, 3}}},
    {{{0, 2}, {1, 3}}},
}};
constexpr std::array<float, 2> detail_strengths{1.85f, 1.f};
constexpr std::array<float, 2> additional_detail_strengths{1.4f, 2.55f};

float smoothTransition(float position, float start, float end) {
    const float t = std::clamp((position - start) / (end - start), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

cv::Mat rightEyeDetailProfile() {
    cv::Mat profile(pair_side, pair_side, CV_32FC3);
    const auto [moderate, strong] = additional_detail_strengths;
    for (int y = 0; y < pair_side; ++y) {
        const float upper = 1.f - smoothTransition((y + .5f) / pair_side, .49f, .60f);
        auto* row = profile.ptr<cv::Vec3f>(y);
        for (int x = 0; x < pair_side; ++x) {
            const float right = smoothTransition((x + .5f) / pair_side, .44f, .56f);
            const float strength = moderate + (strong - moderate) * (upper * right);
            row[x] = {strength, strength, strength};
        }
    }
    return profile;
}

cv::Mat sequenceSpread(const SequenceConditioning& conditioning) {
    cv::Mat minimum, maximum;
    for (std::size_t phase = 0; phase < 7; ++phase) {
        cv::Mat reduced;
        cv::resize(bgr(conditioning.frames.data() + phase * 3 * seed_plane, seed_side),
                   reduced, {pair_side, pair_side}, 0, 0, cv::INTER_AREA);
        cv::max(reduced, 0., reduced);
        cv::min(reduced, 1., reduced);
        if (phase == 0) {
            minimum = reduced.clone();
            maximum = reduced;
        } else {
            cv::min(minimum, reduced, minimum);
            cv::max(maximum, reduced, maximum);
        }
    }
    // The edge model was calibrated with the range reduced to 128 pixels,
    // then expanded back to the inference grid.
    cv::Mat reduced, expanded;
    cv::resize(maximum - minimum, reduced, {128, 128}, 0, 0, cv::INTER_AREA);
    cv::resize(reduced, expanded, {pair_side, pair_side}, 0, 0, cv::INTER_LINEAR);
    return expanded;
}

std::array<cv::Mat, 4> sequenceAnchors(const SequenceConditioning& conditioning, cv::Size size) {
    std::array<cv::Mat, 4> anchors;
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        cv::Mat expanded;
        cv::resize(bgr(conditioning.frames.data() + pair_positions[i] * 3 * seed_plane, seed_side),
                   expanded, size, 0, 0, cv::INTER_CUBIC);
        expanded.convertTo(anchors[i], CV_8UC3, 255.);
    }
    return anchors;
}

cv::Mat exposureTaper(cv::Size size) {
    constexpr int taper_side = 128;
    cv::Mat taper(taper_side, taper_side, CV_32FC1);
    for (int y = 0; y < taper.rows; ++y) {
        auto* row = taper.ptr<float>(y);
        const float dy = ((static_cast<float>(y) + .5f) / taper_side - .575f) / .39f;
        for (int x = 0; x < taper.cols; ++x) {
            const float dx = ((static_cast<float>(x) + .5f) / taper_side - .5f) / .40f;
            const float w = std::clamp((1.f - std::sqrt(dx * dx + dy * dy)) * 2.7f, 0.f, 1.f);
            row[x] = w * w;
        }
    }
    cv::Mat mask;
    cv::resize(taper, mask, size, 0, 0, cv::INTER_CUBIC);
    cv::min(mask, 1., mask);
    cv::threshold(mask, mask, .001, 0., cv::THRESH_TOZERO);
    return mask;
}

void packExposurePair(float* input, const cv::Mat& first, const cv::Mat& second, const cv::Mat& raw,
                      const cv::Mat& spread) {
    const auto images = std::array{rgbBlob(first, pair_side), rgbBlob(second, pair_side), raw};
    for (std::size_t p = 0; p < images.size(); ++p)
        std::copy_n(images[p].ptr<float>(), 3 * pair_plane, input + p * 3 * pair_plane);
    for (int y = 0; y < pair_side; ++y) {
        const auto* line = spread.ptr<cv::Vec3f>(y);
        for (int x = 0; x < pair_side; ++x) {
            const auto index = static_cast<std::size_t>(y * pair_side + x);
            for (std::size_t color = 0; color < 3; ++color)
                input[(9 + color) * pair_plane + index] = line[x][static_cast<int>(2 - color)];
            input[12 * pair_plane + index] = (static_cast<float>(x) + .5f) / pair_side - .5f;
            input[13 * pair_plane + index] = (static_cast<float>(y) + .5f) / pair_side - .5f;
        }
    }
}

cv::Mat addPairDetail(const cv::Mat& anchor, const float* terms, float strength, const cv::Mat& mask,
                      const cv::Mat& local_strength) {
    const auto band = bgr(terms + 3 * pair_plane, pair_side);
    const cv::Mat delta = bgr(terms, pair_side) +
        (local_strength.empty() ? band * strength : band.mul(local_strength));
    cv::Mat detail, output(anchor.size(), CV_8UC3);
    cv::resize(delta, detail, anchor.size(), 0, 0, cv::INTER_CUBIC);
    for (int y = 0; y < anchor.rows; ++y) {
        const auto* original = anchor.ptr<cv::Vec3b>(y);
        const auto* change = detail.ptr<cv::Vec3f>(y);
        const auto* weights = mask.ptr<float>(y);
        auto* row = output.ptr<cv::Vec3b>(y);
        for (int x = 0; x < anchor.cols; ++x)
            for (int c = 0; c < 3; ++c)
                row[x][c] = cv::saturate_cast<unsigned char>(
                    original[x][c] + (change[x][c] * 255.f) * weights[x]);
    }
    return output;
}

void renderExposurePairs(ov::InferRequest& sequence, ov::InferRequest& detail, const cv::Mat& portrait,
                         const fs::path& output, const std::string& device, bool all_pairings,
                         bool expand_detail_levels, bool right_eye_detail, bool export_anchors,
                         portrait_moments::ExposureQuantiles* quantiles) {
    const auto starting = sequenceConditioning(sequence, portrait, false);
    const auto spread = sequenceSpread(starting);
    const auto anchors = sequenceAnchors(starting, portrait.size());
    const auto observation = rgbBlob(portrait, pair_side);
    const auto mask = exposureTaper(portrait.size());
    const portrait_selection::ShortExposurePair camera(1, 30, 5);
    const auto count = all_pairings ? exposure_pairings.size() : 1;
    const auto standard_count = count * detail_strengths.size();
    const auto right_eye_index = standard_count + (expand_detail_levels ? additional_detail_strengths.size() : 0);
    const auto anchor_index = right_eye_index + right_eye_detail;
    std::vector<portrait_moments::ExposureBank> banks(anchor_index);
    portrait_moments::ExposureBank projected_anchors;
    const auto profile = right_eye_detail ? rightEyeDetailProfile() : cv::Mat{};
    for (std::size_t group = 0; group < count; ++group) {
        for (const auto& [i, j] : exposure_pairings[group]) {
            const auto starting_pair = camera.project(portrait, anchors[i], anchors[j], 2, 128);
            if ((export_anchors || quantiles) && group == 0) {
                projected_anchors[i] = starting_pair.first;
                projected_anchors[j] = starting_pair.second;
            }
            packExposurePair(detail.get_input_tensor().data<float>(), starting_pair.first, starting_pair.second,
                             observation, spread);
            const auto started = std::chrono::steady_clock::now();
            detail.infer();
            const auto prediction = detail.get_output_tensor();
            const auto* values = prediction.data<const float>();
            if (!std::all_of(values, values + prediction.get_size(), [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("The exposure detail graph returned non-finite pixels.");
            std::cout << "pair=" << i << ',' << j << " device=" << device << " seconds="
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << '\n';
            const auto render = [&](auto& bank, float strength, const cv::Mat& profile = {}) {
                const auto left = addPairDetail(starting_pair.first, values, strength, mask, profile);
                const auto right = addPairDetail(starting_pair.second, values + 8 * pair_plane,
                                                 strength, mask, profile);
                const auto verified = camera.project(portrait, left, right, 2, 128);
                bank[i] = verified.first;
                bank[j] = verified.second;
            };
            for (std::size_t level = 0; level < detail_strengths.size(); ++level)
                render(banks[group * detail_strengths.size() + level], detail_strengths[level]);
            if (expand_detail_levels && group == 0)
                for (std::size_t level = 0; level < additional_detail_strengths.size(); ++level)
                    render(banks[standard_count + level], additional_detail_strengths[level]);
            if (right_eye_detail && group == 0)
                render(banks[right_eye_index], additional_detail_strengths.front(), profile);
        }
    }
    if (export_anchors)
        banks.push_back(projected_anchors);
    if (quantiles) {
        auto additional = quantiles->generate(portrait, projected_anchors, banks.front());
        banks.insert(banks.end(), additional.begin(), additional.end());
    }
    publishPortraits(output, 4 * banks.size(), [&](const fs::path& path, std::size_t index) {
        writeImage(path, banks[index / 4][index % 4]);
    });
}

void refineExposurePairs(const std::string& device, wchar_t** argv, int argc) {
    const bool all_pairings = std::wstring_view(argv[5]) == L"--all-pairings";
    int first_portrait = all_pairings ? 6 : 5;
    const bool expand_detail_levels = first_portrait < argc &&
        std::wstring_view(argv[first_portrait]) == L"--additional-detail-levels";
    first_portrait += expand_detail_levels;
    const bool right_eye_detail = first_portrait < argc &&
        std::wstring_view(argv[first_portrait]) == L"--right-eye-detail";
    first_portrait += right_eye_detail;
    const bool export_anchors = first_portrait < argc &&
        std::wstring_view(argv[first_portrait]) == L"--export-paired-anchors";
    first_portrait += export_anchors;
    const bool use_quantiles = first_portrait < argc &&
        std::wstring_view(argv[first_portrait]) == L"--quantile-detail";
    const int quantile_model = first_portrait + 1;
    if (use_quantiles)
        first_portrait += 3;
    if (argc < first_portrait + 2 || (argc - first_portrait) % 2 != 0)
        throw std::invalid_argument("Expected portrait and output pairs after the exposure graph.");
    cv::setNumThreads(1);
    ov::Core core;
    auto seed = compilePortraitGraph(core, device, argv[3], {1, 3, seed_side, seed_side}, {1, 21, seed_side, seed_side});
    auto detail = compilePortraitGraph(core, device, argv[4], {1, 14, pair_side, pair_side}, {1, 16, pair_side, pair_side});
    const auto target = detail.get_property(ov::execution_devices).front();
    auto seed_request = seed.create_infer_request();
    auto detail_request = detail.create_infer_request();
    std::optional<portrait_moments::ExposureQuantiles> quantiles;
    if (use_quantiles)
        quantiles.emplace(core, argv[quantile_model], argv[quantile_model + 1], device);
    for (int arg = first_portrait; arg < argc; arg += 2)
        renderExposurePairs(seed_request, detail_request, readPortrait(argv[arg]), argv[arg + 1], target,
                            all_pairings, expand_detail_levels, right_eye_detail, export_anchors,
                            quantiles ? &*quantiles : nullptr);
}

ov::InferRequest landmarkRequest(ov::Core& core, const std::string& device, const std::wstring& path) {
    auto hr = core.read_model(path);
    if (hr->inputs().size() != 1 || hr->input().get_shape() != ov::Shape{1, 3, 256, 256} ||
        hr->input().get_element_type() != ov::element::f32)
        throw std::invalid_argument("Expected an HR-noSA landmark model.");
    // Some exports also return heatmaps. Compile only the named coordinates.
    auto coordinate = hr->output("landmarks");
    auto points = coordinate.get_node_shared_ptr()->input_value(0);
    if (points.get_shape() != ov::Shape{1, 98, 2} || points.get_element_type() != ov::element::f32)
        throw std::invalid_argument("Invalid WFLW coordinate tensor.");
    auto graph = std::make_shared<ov::Model>(ov::OutputVector{points}, hr->get_parameters());
    auto landmarks = core.compile_model(graph, device, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                                        ov::hint::inference_precision(ov::element::f32));
    auto devices = landmarks.get_property(ov::execution_devices);
    if (devices.empty() || !std::ranges::all_of(devices, [&](const auto& d) { return d.starts_with(device); }))
        throw std::runtime_error("Unexpected landmark device.");
    std::cout << "landmarks device=" << devices.front() << '\n';
    return landmarks.create_infer_request();
}

int reflectanceViews(int argc, wchar_t** argv) {
    const bool inspect = std::wstring_view(argv[1])==L"--expression-audit";
    const bool expressions = inspect || std::wstring_view(argv[1])==L"--expression-views";
    const bool directional = std::wstring_view(argv[1]) == L"--directional-views";
    if (std::wstring_view(argv[1]) == L"--directional-score") {
        if (argc < 4 || argc % 2 != 0)
            throw std::invalid_argument("Use --directional-score aligned.png proposal.png [aligned2.png proposal2.png ...]");
        cv::setNumThreads(1);
        for (int i = 2; i < argc; i += 2) {
            portrait_moments::SharpView view{readPortrait(argv[i+1])};
            const bool ok = portrait_moments::assessDirectional(readPortrait(argv[i]), view);
            std::cout << ok << ' ' << view.replay << ' ' << view.support << ' ' << view.detail << std::endl;
        }
        return 0;
    }
    const bool recall = std::wstring_view(argv[1]) == L"--combined-recall";
    const bool profile = std::wstring_view(argv[1]) == L"--profile-views";
    const bool reframed = std::wstring_view(argv[1]) == L"--reframed-views";
    const bool lids = std::wstring_view(argv[1]) == L"--lid-views";
    const bool shutter = std::wstring_view(argv[1]) == L"--shutter-views";
    const bool regional = shutter || std::wstring_view(argv[1]) == L"--regional-views";
    const bool supported = regional || std::wstring_view(argv[1]) == L"--supported-views";
    const bool combine = supported || lids || reframed || profile || recall || std::wstring_view(argv[1]) == L"--combined-views";
    const bool trajectory = combine || std::wstring_view(argv[1]) == L"--trajectory-views";
    const bool components = trajectory || std::wstring_view(argv[1]) == L"--component-views";
    const int first = components ? 5 : 4;
    if (argc < first+2 || (argc-first) % 2 != 0)
        throw std::invalid_argument(components ? "Use --component-views, --trajectory-views, --combined-views, --profile-views, --reframed-views, --lid-views, --supported-views, --regional-views, --shutter-views or --combined-recall CPU|GPU exposure.onnx gfpgan.onnx aligned.png output [aligned2.png output2 ...]" :
                                    "Use --feature-views, --residual-views, --expression-views, --expression-audit, --visible-lid, --reflectance-views or --directional-views CPU|GPU gfpgan.onnx aligned.png output [aligned2.png output2 ...]");
    const std::wstring_view target(argv[2]);
    if (target != L"CPU" && target != L"GPU")
        throw std::invalid_argument("Expected CPU or GPU.");
    const std::string device = target == L"CPU" ? "CPU" : "GPU";
    cv::setNumThreads(1);
    ov::Core core;
    ov::InferRequest motion;
    if (components) {
        auto exposure = compilePortraitGraph(core, device, argv[3], {1,1,192,192}, {1,4,192,192});
        motion = exposure.create_infer_request();
        std::cout << "exposure device=" << exposure.get_property(ov::execution_devices).front() << std::endl;
    }
    portrait_moments::SharpGenerator generator(core, argv[first-1], device);
    for (int i = first; i < argc; i += 2) {
        if (fs::exists(argv[i + 1])) throw std::invalid_argument("Use a new output directory.");
        const auto input = readPortrait(argv[i]);
        std::vector<cv::Mat> audit;
        auto views = std::wstring_view(argv[1])==L"--residual-views" ? generator.residualViews(input) :
                     std::wstring_view(argv[1])==L"--feature-views" ? generator.featureViews(input) :
                           expressions ? generator.expressions(input,inspect ? &audit : nullptr) :
                           std::wstring_view(argv[1])==L"--visible-lid" ? generator.visibleLid(input) :
                           supported ? portrait_moments::supportedDetails(input,generator.lids(input,motion),regional) :
                           lids ? generator.lids(input,motion) :
                           reframed ? generator.reframed(input, motion) :
                           profile ? portrait_moments::profileViews(input, generator.trajectory(input, motion, true)) :
                           recall ? generator.combinedRecall(input,motion) :
                           trajectory ? generator.trajectory(input,motion,combine) :
                           components ? generator.components(input,motion) :
                           directional ? generator.directional(input) : generator.reflectance(input);
        if (shutter) views=portrait_moments::shutterDetails(input,views,motion);
        std::cout << (i - first) / 2 << " views " << views.size();
        for (const auto& view : views)
            std::cout << ' ' << view.hypothesis << ' ' << view.replay << ' ' << view.support << ' ' << view.detail;
        std::cout << std::endl;
        if (!views.empty() || !audit.empty())
            publishPortraits(argv[i + 1], views.size()+audit.size(), [&](const fs::path& path, std::size_t n) {
                writeImage(path, n<audit.size() ? audit[n] : views[n-audit.size()].image);
            });
    }
    return 0;
}

int motionGuides(int argc, wchar_t** argv) {
    const bool generate = std::wstring_view(argv[1]) == L"--motion-views";
    const int first = generate ? 5 : 4;
    if (argc < first + 2 || (argc - first) % 2)
        throw std::invalid_argument(generate ?
            "Use --motion-views CPU|GPU nafnet_fp16.onnx gfpgan.onnx aligned.png output [aligned2.png output2 ...]" :
            "Use --motion-guide CPU|GPU nafnet_fp16.onnx aligned.png output [aligned2.png output2 ...]");
    const std::wstring_view target(argv[2]);
    if (target != L"CPU" && target != L"GPU")
        throw std::invalid_argument("Expected CPU or GPU.");
    const std::string device = target == L"CPU" ? "CPU" : "GPU";
    cv::setNumThreads(1);
    ov::Core core;
    const ov::Shape dims{1, 3, 256, 256};
    auto model = compilePortraitGraph(core, device, argv[3], dims, dims);
    auto request = model.create_infer_request();
    std::cout << "NAFNet " << model.get_property(ov::execution_devices).front() << '\n';
    std::optional<portrait_moments::SharpGenerator> generator;
    if (generate) generator.emplace(core, argv[4], device);
    for (int i = first; i < argc; i += 2) {
        if (fs::exists(argv[i + 1])) throw std::invalid_argument("Use a new output directory.");
        const auto raw = readPortrait(argv[i]);
        auto infer = [&](double along) {
            const auto input = portrait_moments::motionInput(raw, along);
            const auto blob = rgbBlob(input.pixels, 256);
            std::copy_n(blob.ptr<float>(), blob.total(), request.get_input_tensor().data<float>());
            request.infer();
            const auto output = request.get_output_tensor();
            const cv::Mat predicted = bgr(output.data<const float>(), 256) * 255.f;
            return portrait_moments::motionResidual(raw, input, predicted);
        };
        const cv::Mat narrow = infer(.18);
        const cv::Mat guide = portrait_moments::motionGuide(narrow);
        if (!generate) {
            publishPortraits(argv[i + 1], 1, [&](const fs::path& path, std::size_t) { writeImage(path, guide); });
            continue;
        }
        cv::Mat combined;
        cv::Mat wide8, narrow8;
        infer(.30).convertTo(wide8, CV_8U);
        narrow.convertTo(narrow8, CV_8U);
        cv::addWeighted(wide8, .62, narrow8, .38, 0., combined);
        const auto views = generator->motion(raw, combined, guide);
        std::cout << (i - first) / 2 << " views " << views.size();
        for (const auto& view : views)
            std::cout << ' ' << view.hypothesis << ' ' << view.replay << ' ' << view.support << ' ' << view.detail;
        std::cout << std::endl;
        if (!views.empty())
            publishPortraits(argv[i + 1], views.size(), [&](const fs::path& path, std::size_t n) {
                writeImage(path, views[n].image);
            });
    }
    return 0;
}

int sharpViews(int argc, wchar_t** argv) {
    const std::wstring_view mode(argv[1]);
    const bool edges = mode == L"--edge-views";
    const bool lighting = mode == L"--light-views";
    const bool structures = mode == L"--structure-views";
    const bool gradients = structures || mode == L"--gradient-views";
    if (structures && (argc < 8 || argc % 2 != 0))
        throw std::invalid_argument("Use --structure-views CPU|GPU exposure.onnx gfpgan.onnx bank.bin aligned.png output [aligned2.png output2 ...]");
    const bool shutter = gradients || lighting || edges || mode == L"--shutter-views";
    const bool levelViews = shutter || mode == L"--level-views";
    const bool fitted = levelViews || mode == L"--fitted-views";
    const bool detail = mode == L"--exposure-detail";
    const bool screenColor = mode == L"--sharp-screen-color";
    const bool color = screenColor || mode == L"--sharp-color";
    const bool evidence = mode == L"--sharp-evidence";
    const bool projected = color || evidence || mode == L"--sharp-projected" || mode == L"--sharp-screen-projected";
    const bool calibrated = mode == L"--sharp-screen-calibrated";
    const bool cover = calibrated || mode == L"--sharp-cover" || mode == L"--sharp-screen-cover";
    const int first = (detail || fitted) && !structures ? 5 : 6;
    if (argc < first + 2 || (argc - first) % 2)
        throw std::invalid_argument("Use --exposure-detail|--fitted-views|--level-views|--shutter-views|--edge-views|--light-views|--gradient-views CPU|GPU exposure.onnx gfpgan.onnx aligned.png output [aligned2.png output2 ...]\n"
                                    "or --sharp-views|--sharp-screen|--sharp-cover|--sharp-screen-cover|--sharp-screen-calibrated|--sharp-projected|--sharp-screen-projected|--sharp-color|--sharp-screen-color|--sharp-evidence CPU|GPU exposure.onnx gfpgan.onnx landmarks.onnx "
                                    "aligned.png output [aligned2.png output2 ...]");
    std::wstring_view name(argv[2]);
    if (name != L"CPU" && name != L"GPU")
        throw std::invalid_argument("Expected CPU or GPU.");
    std::string device = name == L"GPU" ? "GPU" : "CPU";
    for (int i = first + 1; i < argc; i += 2)
        if (fs::exists(argv[i]))
            throw std::invalid_argument("Use a new output directory.");
    cv::setNumThreads(1);
    ov::Core core;
    std::optional<portrait_moments::StructureBank> bank;
    if (structures)
        bank.emplace(argv[5]);
    auto exposure = compilePortraitGraph(core, device, argv[3], {1, 1, 192, 192}, {1, 4, 192, 192});
    auto motion = exposure.create_infer_request();
    std::cout << "exposure device=" << exposure.get_property(ov::execution_devices).front() << '\n';
    ov::InferRequest shape;
    if (!detail && !fitted)
        shape = landmarkRequest(core, device, argv[5]);
    portrait_moments::SharpGenerator generator(core, argv[4], device);
    int status = 0;
    for (int i = first; i < argc; i += 2) {
        auto raw = readPortrait(argv[i]);
        if (screenColor || calibrated || mode == L"--sharp-screen-projected" || mode == L"--sharp-screen" || mode == L"--sharp-screen-cover")
            raw = portrait_moments::screenInput(raw);
        const auto changes = portrait_moments::inferChanges(raw, motion);
        auto views = shutter ? portrait_moments::curvedExposure(raw, changes)
                             : portrait_moments::bracketViews(raw, changes);
        cv::Mat guideImage;
        if (projected) {
            views = portrait_moments::calibrateExposure(raw, views);
            // The exposure correction can move the midpoint itself.
            cv::addWeighted(views.front(), .5, views.back(), .5, 0., guideImage);
        } else
            guideImage = raw;
        std::vector<cv::Mat> drafts;
        if (!fitted)
            drafts = generator.generate(guideImage, views, projected);
        std::vector<portrait_moments::SharpView> selected;
        if (gradients) {
            selected = generator.gradients(raw, views);
            if (bank)
                selected = bank->expand(raw, selected);
        } else if (lighting) {
            selected = generator.lighting(raw, views);
        } else if (edges) {
            selected = generator.edges(raw, views);
        } else if (shutter) {
            selected = generator.shutter(raw, views);
        } else if (fitted) {
            views = portrait_moments::calibrateExposure(raw, views);
            views = portrait_moments::transportExposure(raw, views);
            if (views.empty())
                throw std::runtime_error("Missing shutter position for the alternate guide.");
            selected = generator.fitted(raw, views.back(), levelViews);
        } else if (color && drafts.size() == views.size()) {
            if (screenColor) {
                // Generate independently of the motion estimates. Filtering
                // affects only the extra guide, never the measured input.
                drafts.push_back(generator.generate(raw, {raw}).front());
                cv::Mat softened;
                cv::GaussianBlur(raw, softened, {}, 3.5);
                drafts.push_back(generator.generate(softened, {softened}).front());
                views.push_back(raw);
                views.push_back(raw);
            }
            selected = portrait_moments::colorViews(raw, views, drafts, shape);
        } else if (projected)
            selected = portrait_moments::projectedViews(raw, views, drafts, shape, evidence);
        else if (cover) {
            std::vector<std::vector<cv::Mat>> families;
            families.push_back(std::move(drafts));
            if (calibrated) {
                auto proposals = portrait_moments::calibrateExposure(raw, views);
                // A common correction cancels out of the difference between endpoints.
                // Use their midpoint as the second guide and keep the raw path above.
                cv::Mat guide;
                cv::addWeighted(proposals.front(), .5, proposals.back(), .5, 0., guide);
                families.push_back(generator.generate(guide, proposals));
            } else {
                for (float amount : {1.f, 1.8f}) {
                    auto guide = portrait_moments::refineProfiles(raw, raw, amount);
                    auto proposals = portrait_moments::bracketViews(guide, portrait_moments::inferChanges(guide, motion));
                    families.push_back(generator.generate(guide, proposals));
                }
            }
            // Assess every proposal against the same observation, never its enhanced guide.
            selected = portrait_moments::sharpCover(raw, families, shape);
        } else if (detail)
            selected = portrait_moments::exposureDetail(raw, views, drafts);
        else
            selected = portrait_moments::selectSharp(raw, drafts, shape);
        const int sample = (i - first) / 2;
        if (selected.empty()) {
            std::cout << "sample=" << sample << " rejected\n";
            status = 2;
            continue;
        }
        publishPortraits(argv[i + 1], selected.size(), [&](const fs::path& path, std::size_t index) {
            writeImage(path, selected.at(index).image);
        });
        for (const auto& view : selected)
            std::cout << "sample=" << sample << " branch=" << view.hypothesis
                      << " replay=" << view.replay << " detail=" << view.detail
                      << " support=" << view.support << '\n';
        std::cout.flush();
    }
    return status;
}

int phaseMode(int argc, wchar_t** argv) {
    const bool refineAxes = std::wstring_view(argv[1]) == L"--phase-axes-net";
    const bool axes = refineAxes || std::wstring_view(argv[1]) == L"--phase-axes";
    const bool recall = std::wstring_view(argv[1]) == L"--phase-recall";
    const bool cover = std::wstring_view(argv[1]) == L"--phase-cover";
    const bool bankOnly = std::wstring_view(argv[1]) == L"--phase-bank";
    const bool auditRank = std::wstring_view(argv[1]) == L"--phase-ranked-audit";
    const bool polishAudit = std::wstring_view(argv[1]) == L"--phase-polish-audit";
    const bool inspectSamples = std::wstring_view(argv[1]) == L"--phase-sampled-audit";
    const bool explore = std::wstring_view(argv[1]) == L"--phase-explore";
    const bool sampled = explore || inspectSamples || std::wstring_view(argv[1]) == L"--phase-sampled";
    const bool adaptive = std::wstring_view(argv[1]) == L"--phase-adaptive";
    const bool resolved = adaptive || std::wstring_view(argv[1]) == L"--phase-resolved";
    const bool inspectFusion = std::wstring_view(argv[1]) == L"--phase-fusion-audit";
    const bool fusion = inspectFusion || std::wstring_view(argv[1]) == L"--phase-fusion";
    const bool inspectOptics = inspectFusion || std::wstring_view(argv[1]) == L"--phase-optics-audit";
    const bool optics = resolved || fusion || inspectOptics || std::wstring_view(argv[1]) == L"--phase-optics";
    const bool inspectGallery = inspectOptics || std::wstring_view(argv[1]) == L"--phase-gallery-audit";
    const bool gallery = sampled || optics || inspectGallery || std::wstring_view(argv[1]) == L"--phase-gallery";
    const bool inspectConditioned = inspectGallery || std::wstring_view(argv[1]) == L"--phase-conditioned-audit";
    const bool conditioned = gallery || inspectConditioned || std::wstring_view(argv[1]) == L"--phase-conditioned";
    const bool inspectAnchors = std::wstring_view(argv[1]) == L"--phase-anchored-audit";
    const bool anchored = inspectAnchors || std::wstring_view(argv[1]) == L"--phase-anchored";
    const bool auditFocus = std::wstring_view(argv[1]) == L"--phase-focus-audit";
    const bool focus = auditFocus || std::wstring_view(argv[1]) == L"--phase-focus";
    const bool inspectSequence = std::wstring_view(argv[1]) == L"--phase-sequence-audit";
    const bool inspectBalance = std::wstring_view(argv[1]) == L"--phase-balanced-audit";
    const bool inspectPaths = std::wstring_view(argv[1]) == L"--phase-paths-audit";
    const bool inspectRender = inspectPaths || std::wstring_view(argv[1]) == L"--phase-render-audit";
    const bool project = std::wstring_view(argv[1]) == L"--phase-project";
    const bool preferDetail = std::wstring_view(argv[1]) == L"--phase-photo-detail";
    const bool reproject = std::wstring_view(argv[1]) == L"--phase-reproject";
    const bool windowed = std::wstring_view(argv[1]) == L"--phase-window";
    const bool visible = windowed || std::wstring_view(argv[1]) == L"--phase-visible";
    const bool layers = visible || std::wstring_view(argv[1]) == L"--phase-layers";
    const bool highlight = layers || std::wstring_view(argv[1]) == L"--phase-highlight";
    const bool travel = highlight || std::wstring_view(argv[1]) == L"--phase-travel";
    const bool appearances = travel || reproject || std::wstring_view(argv[1]) == L"--phase-appearances";
    const bool consensus = appearances || std::wstring_view(argv[1]) == L"--phase-consensus";
    const bool photographic = consensus || preferDetail || std::wstring_view(argv[1]) == L"--phase-photo";
    const bool structure = photographic || std::wstring_view(argv[1]) == L"--phase-structure";
    const bool integral = structure || std::wstring_view(argv[1]) == L"--phase-integral";
    const bool render = integral || project || inspectRender || std::wstring_view(argv[1]) == L"--phase-render";
    const bool balance = render || inspectBalance || std::wstring_view(argv[1]) == L"--phase-balanced";
    const bool inspectLocal = inspectBalance || std::wstring_view(argv[1]) == L"--phase-local-audit";
    const bool central = std::wstring_view(argv[1]) == L"--phase-central";
    const bool localMotion = balance || central || inspectLocal || std::wstring_view(argv[1]) == L"--phase-local";
    const bool sequence = localMotion || inspectSequence || std::wstring_view(argv[1]) == L"--phase-sequence";
    const bool polish = sequence || focus || anchored || polishAudit || std::wstring_view(argv[1]) == L"--phase-polish";
    const bool ranked = polish || auditRank || std::wstring_view(argv[1]) == L"--phase-ranked";
    const bool auditClean = auditRank || std::wstring_view(argv[1]) == L"--phase-clean-audit";
    const bool guarded = std::wstring_view(argv[1]) == L"--phase-guarded";
    const bool clean = ranked || guarded || auditClean || std::wstring_view(argv[1]) == L"--phase-clean";
    const bool auditModes = bankOnly || auditClean || std::wstring_view(argv[1]) == L"--phase-modes-audit";
    const bool modes = clean || auditModes || std::wstring_view(argv[1]) == L"--phase-modes";
    const bool pair = modes || axes || recall || cover || std::wstring_view(argv[1]) == L"--phase-pair";
    const bool audit = auditModes || std::wstring_view(argv[1]) == L"--phase-audit";
    const bool scales = std::wstring_view(argv[1]) == L"--phase-scales";
    const bool lighting = std::wstring_view(argv[1]) == L"--phase-lights";
    const bool supplement = std::wstring_view(argv[1]) == L"--phase-supplement";
    const bool reflected = std::wstring_view(argv[1]) == L"--phase-reflected";
    const bool portraits = lighting || reflected || supplement || std::wstring_view(argv[1]) == L"--phase-portraits";
    using portrait_moments::PhaseMode;
    const auto mode = lighting ? PhaseMode::Lights : reflected ? PhaseMode::Reflected :
                      supplement ? PhaseMode::Supplement : PhaseMode::Direct;
    const int first = render ? 12 : anchored ? 11 : localMotion ? 10 : polish ? 9 : clean ? 8 : (refineAxes || modes || gallery) ? 7 : (conditioned || portraits || pair) ? 6 : 5;
    if (argc < first + 2 || (argc - first) % 2)
        throw std::invalid_argument("Use --phase-views|--phase-audit|--phase-scales CPU|GPU exposure.onnx phase.onnx image output or "
                                    "--phase-explore|--phase-sampled|--phase-sampled-audit|--phase-adaptive|--phase-resolved|--phase-fusion|--phase-fusion-audit|--phase-optics|--phase-optics-audit|--phase-gallery|--phase-gallery-audit CPU|GPU exposure.onnx observe.onnx gfpgan.onnx landmarks.onnx image output or "
                                    "--phase-conditioned|--phase-conditioned-audit CPU|GPU exposure.onnx observe.onnx gfpgan.onnx image output or "
                                    "--phase-anchored|--phase-anchored-audit CPU|GPU exposure.onnx phase.onnx alternate.onnx modes.onnx judge.onnx detail.onnx gfpgan.onnx landmarks.onnx image output or "
                                    "--phase-window|--phase-visible|--phase-layers|--phase-highlight|--phase-travel|--phase-reproject|--phase-appearances|--phase-consensus|--phase-photo-detail|--phase-photo|--phase-structure|--phase-integral|--phase-paths-audit|--phase-project|--phase-render|--phase-render-audit CPU|GPU exposure.onnx phase.onnx alternate.onnx modes.onnx judge.onnx detail.onnx local.onnx gfpgan.onnx landmarks.onnx image output or "
                                    "--phase-local|--phase-central|--phase-balanced|--phase-balanced-audit|--phase-local-audit CPU|GPU exposure.onnx phase.onnx alternate.onnx modes.onnx judge.onnx detail.onnx local.onnx image output or "
                                    "--phase-sequence|--phase-sequence-audit|--phase-focus|--phase-focus-audit|--phase-polish|--phase-polish-audit CPU|GPU exposure.onnx phase.onnx alternate.onnx modes.onnx judge.onnx detail.onnx image output or "
                                    "--phase-clean|--phase-clean-audit|--phase-guarded|--phase-ranked|--phase-ranked-audit CPU|GPU exposure.onnx phase.onnx alternate.onnx modes.onnx judge.onnx image output or "
                                    "--phase-bank|--phase-modes|--phase-modes-audit CPU|GPU exposure.onnx phase.onnx alternate.onnx modes.onnx image output or "
                                    "--phase-axes-net CPU|GPU exposure.onnx phase.onnx alternate.onnx oriented.onnx image output or "
                                    "--phase-pair|--phase-cover|--phase-recall|--phase-axes CPU|GPU exposure.onnx phase.onnx alternate.onnx image output or "
                                    "--phase-portraits|--phase-lights|--phase-reflected|--phase-supplement CPU|GPU exposure.onnx phase.onnx gfpgan.onnx image output.");
    const std::wstring_view requested(argv[2]);
    if (requested != L"CPU" && requested != L"GPU")
        throw std::invalid_argument("Expected CPU or GPU.");
    const std::string device = requested == L"CPU" ? "CPU" : "GPU";
    cv::setNumThreads(1);
    ov::Core core;
    auto exposure = compilePortraitGraph(core, device, argv[3], {1,1,192,192}, {1,4,192,192});
    auto phase = compilePortraitGraph(core, device, argv[4], {1,5,512,512}, {1,4,512,512});
    auto motion = exposure.create_infer_request(), correction = phase.create_infer_request();
    ov::CompiledModel localGraph;
    ov::InferRequest localRequest;
    if (localMotion) {
        localGraph = compilePortraitGraph(core, device, argv[9], {1,5,512,512}, {1,4,512,512});
        localRequest = localGraph.create_infer_request();
    }
    ov::CompiledModel detailGraph;
    ov::InferRequest detailRequest;
    if (polish) {
        detailGraph = compilePortraitGraph(core, device, argv[8], {1,2,512,512}, {1,1,512,512});
        detailRequest = detailGraph.create_infer_request();
    }
    ov::CompiledModel evaluator;
    ov::InferRequest judge;
    if (clean) {
        evaluator = compilePortraitGraph(core, device, argv[7], {4,ranked ? 2u : 1u,64,64}, {4,1,1,1});
        judge = evaluator.create_infer_request();
    }
    ov::CompiledModel refinement;
    ov::InferRequest third;
    if (refineAxes || modes) {
        refinement = compilePortraitGraph(core, device, argv[6], {1,5,512,512}, {1,4,512,512});
        third = refinement.create_infer_request();
    }
    ov::CompiledModel alternate;
    ov::InferRequest second;
    if (pair) {
        alternate = compilePortraitGraph(core, device, argv[5], {1,5,512,512}, {1,4,512,512});
        second = alternate.create_infer_request();
    }
    std::unique_ptr<portrait_moments::SharpGenerator> generator;
    ov::InferRequest geometry;
    if (anchored) {
        geometry = landmarkRequest(core,device,argv[10]);
        generator = std::make_unique<portrait_moments::SharpGenerator>(core,argv[9],device);
    }
    if (render) {
        geometry = landmarkRequest(core,device,argv[11]);
        generator = std::make_unique<portrait_moments::SharpGenerator>(core,argv[10],device);
    }
    if (gallery) geometry = landmarkRequest(core,device,argv[6]);
    if (portraits || conditioned)
        generator = std::make_unique<portrait_moments::SharpGenerator>(core, argv[5], device);
    for (int i = first; i < argc; i += 2) {
        const auto raw = readPortrait(argv[i]);
        const auto changes = portrait_moments::inferChanges(raw, motion);
        portrait_moments::ModeTrace bank;
        auto& trace = bank.residual;
        auto views = modes ? portrait_moments::phaseModes(raw, changes, correction, second, third, (clean || auditModes) ? &bank : nullptr, bankOnly)
                           : cover ? portrait_moments::phaseCover(raw, changes, correction, second)
                           : pair ? portrait_moments::phasePair(raw, changes, correction, second, recall)
                                 : scales ? portrait_moments::phaseScales(raw, changes, motion, correction)
                                  : portrait_moments::phaseViews(raw, changes, correction, conditioned ? nullptr : generator.get(),
                                        mode, audit || conditioned ? &trace : nullptr);
        if (axes) views = portrait_moments::extendMotionAxes(raw, std::move(views), refineAxes ? &third : nullptr);
        if (clean) {
            std::array<std::array<float,4>,12> scores{};
            const auto previous = views;
            portrait_moments::preferCleanModes(raw, views, bank, judge, scores);
            // Every swap overlaps only its own original. Restoring that
            // original therefore preserves the remaining pairwise checks.
            if (guarded) {
                for (size_t slot = 0; slot < views.size(); ++slot) {
                    const auto& old = previous[slot];
                    if (old.hypothesis % 8 >= 4 || views[slot].replay < old.replay)
                        views[slot] = old;
                }
            }
            if (auditClean) {
                for (size_t n = 0; n < scores.size(); ++n) {
                    std::cout << "patch=" << n;
                    for (float value : scores[n]) std::cout << ' ' << value;
                    std::cout << '\n';
                }
            }
            std::cout << "judge device=" << evaluator.get_property(ov::execution_devices).front() << '\n';
        }
        std::vector<cv::Mat> diagnostics;
        if (polish) {
            const auto initialCount = views.size();
            std::vector<cv::Mat> trials;
            if (polishAudit) for (const auto& v : views) diagnostics.push_back(v.image);
            portrait_moments::polishPortraits(raw, views, bank, detailRequest, polishAudit ? &trials : nullptr);
            std::cout << "detail device=" << detailGraph.get_property(ov::execution_devices).front()
                      << " initial=" << initialCount << " final=" << views.size() << '\n';
            diagnostics.insert(diagnostics.end(), trials.begin(), trials.end());
            if (focus) portrait_moments::focusPortraits(raw, views, bank, auditFocus ? &diagnostics : nullptr);
            if (sequence) portrait_moments::refineInMotion(raw, views, bank, detailRequest,
                                                             inspectSequence ? &diagnostics : nullptr);
        }
        if (localMotion) {
            const auto count = views.size();
            portrait_moments::appendLocalMotion(raw, changes, localRequest, views,
                                                inspectLocal || render ? &diagnostics : nullptr, central, balance);
            std::cout << "local device=" << localGraph.get_property(ov::execution_devices).front()
                      << " previous=" << count << " final=" << views.size() << '\n';
        }
        if (render) {
            portrait_moments::PhaseTrace local;
            for (size_t n=0;n<local.views.size();++n) local.views[n].image=diagnostics.at(n);
            diagnostics.clear();
            const size_t positions=views.size();
            views=generator->renderMotion(raw,local,views,geometry,(inspectRender || integral) ? &diagnostics : nullptr,project);
            if (integral) {
                std::array<std::array<cv::Mat,4>,3> paths;
                for (size_t n=0;n<4;++n) {
                    paths[0][n]=bank.temporal[n];
                    paths[1][n]=bank.temporal[n+4];
                    paths[2][n]=local.views[n].image;
                }
                std::vector<cv::Mat> drafts;
                for (size_t n=positions;n<diagnostics.size();n+=2) drafts.push_back(diagnostics[n]);
                if (structure) {
                    std::vector<cv::Mat> phases(diagnostics.begin(),diagnostics.begin()+positions), rendered;
                    for (size_t n=positions+1;n<diagnostics.size();n+=2) rendered.push_back(diagnostics[n]);
                    std::vector<std::array<cv::Mat,3>> stages;
                    views=portrait_moments::contourMotion(raw,views,paths,phases,drafts,rendered,photographic,
                                                          preferDetail ? &stages : nullptr,consensus);
                    if (preferDetail) portrait_moments::preferPhotoDetail(raw,stages,views);
                    // A relit expression is not a registered motion draft.
                    // Transferring it back into a clipped path can produce ghost eyes.
                    if (appearances && !drafts.empty()) {
                        std::array<portrait_moments::ShutterFit,3> detailPaths;
                        portrait_moments::extendAppearances(raw,paths,views,reproject ? &detailPaths : nullptr);
                        if (travel) portrait_moments::preferTravel(raw,drafts,views);
                        if (reproject) portrait_moments::preferExposureDetail(raw,drafts,detailPaths,views);
                    }
                } else views=portrait_moments::integrateMotion(raw,views,paths,drafts);
                diagnostics.clear();
            }
            if (layers) generator->appendLayers(raw,views);
            else if (highlight) generator->appendHighlight(raw,views);
            if (visible) generator->refineSingle(raw,views);
            if (inspectPaths) {
                std::vector<cv::Mat> paths(bank.temporal.begin(),bank.temporal.end());
                for (const auto& v : local.views) paths.push_back(v.image);
                diagnostics.insert(diagnostics.begin(),paths.begin(),paths.end());
            }
        }
        if (sampled)
            views = generator->sampleExpressions(raw,trace,geometry,inspectSamples ? &diagnostics : nullptr,explore);
        else if (conditioned)
            views = generator->conditioned(raw, trace, inspectConditioned ? &diagnostics : nullptr,
                                           gallery ? &geometry : nullptr, optics, fusion, resolved, adaptive);
        if (anchored)
            generator->appendAnchored(raw, geometry, views, inspectAnchors ? &diagnostics : nullptr);
        portrait_moments::ObservationWindow window;
        if (windowed) {
            portrait_moments::refineAperture(raw,views);
            window=portrait_moments::observationWindow(raw);
            const auto count=views.size();
            portrait_moments::removeReflectedDuplicates(raw,window,views);
            portrait_moments::refineAsymmetric(raw,window,views);
            std::cout<<"window detected="<<window.detected<<" uncertain="<<window.uncertain
                     <<" valid="<<cv::countNonZero(window.valid)<<" redundant="<<(count-views.size())<<'\n';
        }
        const auto offset = auditModes ? bank.temporal.size() : 0;
        publishPortraits(argv[i+1], audit ? offset + trace.views.size() : diagnostics.size() + views.size(), [&](const fs::path& path, std::size_t n) {
            if (n < diagnostics.size()) writeImage(path, diagnostics[n]);
            else if (n < offset) writeImage(path, bank.temporal[n]);
            else if (windowed) writeImage(path,window.render(views[n-diagnostics.size()].image));
            else writeImage(path, audit ? trace.views[n-offset].image : views[n-diagnostics.size()].image);
        });
        if (audit && !bankOnly) {
            for (size_t n = 0; n < trace.views.size(); ++n) {
                const auto& v = trace.views[n];
                const bool joint = v.hypothesis >= 4;
                std::cout << (auditClean ? "initial=" : "audit=") << n << " eligible=" << trace.eligible[n] << " rank=" << trace.rank[n]
                          << " joint=" << joint << " agreement=" << (joint ? v.support : v.replay)
                          << " detail=" << v.detail << '\n';
            }
        }
        for (const auto& v : views) {
            const bool direct = portraits && !supplement;
            const bool joint = render ? (integral && v.hypothesis>=(photographic ? 64 : 48)) :
                (!direct && !conditioned && v.hypothesis % 8 >= 4);
            if (pair && !render) std::cout << "branch=" << v.hypothesis / 8 << ' ';
            if (supplement) std::cout << "generated=" << (v.hypothesis >= 8) << ' ';
            if (scales) std::cout << "scale=" << std::array{1., .625, 1.30}.at(v.hypothesis / 8) << ' ';
            const int index = (conditioned || render) ? v.hypothesis : direct ? ((v.hypothesis - 91) % 2) * 3 : v.hypothesis % 4;
            if (lighting) std::cout << "guide=" << (v.hypothesis < 93 ? "log" : "diffuse") << ' ';
            std::cout << "phase=" << index << " joint=" << joint << " agreement="
                      << (joint ? v.support : v.replay) << " detail=" << v.detail << '\n';
        }
        if (refineAxes || modes) std::cout << "refinement device=" << refinement.get_property(ov::execution_devices).front() << '\n';
        if (pair) std::cout << "alternate device=" << alternate.get_property(ov::execution_devices).front() << '\n';
        std::cout << "phase device=" << phase.get_property(ov::execution_devices).front()
                  << " exposure=" << exposure.get_property(ov::execution_devices).front() << std::endl;
    }
    return 0;
}

void contrast(const std::string& device, wchar_t** argv, int argc, bool brackets) {
    if (argc < 6 || argc % 2)
        throw std::invalid_argument("Expected portrait and output pairs after the exposure model.");
    cv::setNumThreads(1);
    ov::Core core;
    auto model = compilePortraitGraph(core, device, argv[3], {1, 1, 192, 192}, {1, 4, 192, 192});
    auto request = model.create_infer_request();
    for (int arg = 4; arg < argc; arg += 2) {
        const auto raw = readPortrait(argv[arg]);
        const auto changes = portrait_moments::inferChanges(raw, request);
        std::vector<cv::Mat> result;
        const std::wstring_view mode(argv[1]);
        if (mode == L"--moving-views" || mode == L"--stationary-views") {
            const auto views = portrait_moments::motionViews(raw, changes, mode == L"--moving-views");
            for (const auto& v : views) {
                result.push_back(v.image);
                std::cout << "phase=" << v.hypothesis % 4 << " joint=" << (v.hypothesis >= 4)
                          << " agreement=" << (v.hypothesis >= 4 ? v.support : v.replay)
                          << " detail=" << v.detail << '\n';
            }
        } else if (mode == L"--exposure-states") {
            result = portrait_moments::exposureStates(raw, changes, portrait_moments::componentTrack(raw,request));
        } else if (std::wstring_view(argv[1]) == L"--exposure-curved") {
            result = portrait_moments::curvedExposure(raw, changes);
        } else if (brackets) {
            result = portrait_moments::bracketViews(raw, changes);
            const bool transport = std::wstring_view(argv[1]) == L"--exposure-transport";
            if (transport || std::wstring_view(argv[1]) == L"--exposure-calibrated")
                result = portrait_moments::calibrateExposure(raw, result);
            if (transport)
                result = portrait_moments::transportExposure(raw, result);
        } else
            result.push_back(portrait_moments::fuseContrast(raw, changes, portrait_moments::middleView(raw, changes)));
        publishPortraits(argv[arg + 1], result.size(), [&](const fs::path& path, std::size_t index) {
            writeImage(path, result.at(index));
        });
        std::cout << "contrast device=" << model.get_property(ov::execution_devices).front() << '\n';
    }
}

void produce(const std::string& device, const fs::path& graph, const cv::Mat& portrait,
             const fs::path& output, const std::vector<float>& requested) {
    constexpr int side = 256;
    constexpr std::size_t plane = side * side;
    cv::setNumThreads(1);
    const cv::Mat tensor = rgbBlob(portrait, side);

    ov::Core core;
    core.add_extension(std::make_shared<ov::frontend::onnx::ConversionExtension>("DeformConv", convertDeformableConvolution));
    auto compiled = compilePortraitGraph(core, device, graph, {1, 4, side, side}, {1, 3, side, side});
    const auto devices = compiled.get_property(ov::execution_devices);
    auto request = compiled.create_infer_request();
    auto input = request.get_input_tensor();
    std::copy_n(tensor.ptr<float>(), 3 * plane, input.data<float>());
    publishPortraits(output, requested.size(), [&](const fs::path& path, std::size_t index) {
        const auto time = std::chrono::steady_clock::now();
        std::fill_n(input.data<float>() + 3 * plane, plane, requested[index]);
        request.infer();
        auto result = request.get_output_tensor();
        auto* values = result.data<float>();
        if (!std::all_of(values, values + 3 * plane, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("The model returned non-finite pixels.");
        cv::Mat expanded, image;
        cv::resize(bgr(values, side), expanded, portrait.size(), 0, 0, cv::INTER_CUBIC);
        expanded.convertTo(image, CV_8UC3, 255.0);
        writeImage(path, image);
        std::cout << path.filename().string() << " moment=" << requested[index] << " device=" << devices.front()
                  << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - time).count() << '\n';
    });
}
}

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc > 1 && (std::wstring_view(argv[1]) == L"--phase-views" || std::wstring_view(argv[1]) == L"--phase-portraits" ||
                         std::wstring_view(argv[1]) == L"--phase-window" ||
                         std::wstring_view(argv[1]) == L"--phase-visible" ||
                         std::wstring_view(argv[1]) == L"--phase-layers" ||
                         std::wstring_view(argv[1]) == L"--phase-highlight" || std::wstring_view(argv[1]) == L"--phase-travel" || std::wstring_view(argv[1]) == L"--phase-reproject" || std::wstring_view(argv[1]) == L"--phase-appearances" || std::wstring_view(argv[1]) == L"--phase-consensus" || std::wstring_view(argv[1]) == L"--phase-photo-detail" || std::wstring_view(argv[1]) == L"--phase-photo" || std::wstring_view(argv[1]) == L"--phase-structure" || std::wstring_view(argv[1]) == L"--phase-integral" || std::wstring_view(argv[1]) == L"--phase-paths-audit" || std::wstring_view(argv[1]) == L"--phase-project" || std::wstring_view(argv[1]) == L"--phase-render" || std::wstring_view(argv[1]) == L"--phase-render-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-balanced" || std::wstring_view(argv[1]) == L"--phase-balanced-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-central" ||
                         std::wstring_view(argv[1]) == L"--phase-local" || std::wstring_view(argv[1]) == L"--phase-local-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-sequence" || std::wstring_view(argv[1]) == L"--phase-sequence-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-focus" || std::wstring_view(argv[1]) == L"--phase-focus-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-polish" || std::wstring_view(argv[1]) == L"--phase-polish-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-explore" || std::wstring_view(argv[1]) == L"--phase-sampled" || std::wstring_view(argv[1]) == L"--phase-sampled-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-adaptive" || std::wstring_view(argv[1]) == L"--phase-resolved" ||
                         std::wstring_view(argv[1]) == L"--phase-fusion" || std::wstring_view(argv[1]) == L"--phase-fusion-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-optics" || std::wstring_view(argv[1]) == L"--phase-optics-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-gallery" ||
                         std::wstring_view(argv[1]) == L"--phase-gallery-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-conditioned" ||
                         std::wstring_view(argv[1]) == L"--phase-conditioned-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-anchored" ||
                         std::wstring_view(argv[1]) == L"--phase-anchored-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-bank" || std::wstring_view(argv[1]) == L"--phase-ranked" ||
                         std::wstring_view(argv[1]) == L"--phase-ranked-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-guarded" ||
                         std::wstring_view(argv[1]) == L"--phase-clean" || std::wstring_view(argv[1]) == L"--phase-clean-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-modes" || std::wstring_view(argv[1]) == L"--phase-modes-audit" ||
                         std::wstring_view(argv[1]) == L"--phase-cover" ||
                         std::wstring_view(argv[1]) == L"--phase-recall" ||
                         std::wstring_view(argv[1]) == L"--phase-axes" || std::wstring_view(argv[1]) == L"--phase-axes-net" ||
                         std::wstring_view(argv[1]) == L"--phase-audit" || std::wstring_view(argv[1]) == L"--phase-pair" ||
                         std::wstring_view(argv[1]) == L"--phase-reflected" ||
                         std::wstring_view(argv[1]) == L"--phase-supplement" ||
                         std::wstring_view(argv[1]) == L"--phase-scales" || std::wstring_view(argv[1]) == L"--phase-lights"))
            return phaseMode(argc, argv);
        if (argc > 1 && (std::wstring_view(argv[1]) == L"--motion-guide" || std::wstring_view(argv[1]) == L"--motion-views"))
            return motionGuides(argc, argv);
        if (argc > 1 && (std::wstring_view(argv[1]) == L"--reflectance-views" ||
                         std::wstring_view(argv[1]) == L"--feature-views" ||
                         std::wstring_view(argv[1]) == L"--residual-views" ||
                         std::wstring_view(argv[1]) == L"--expression-views" ||
                         std::wstring_view(argv[1]) == L"--expression-audit" ||
                         std::wstring_view(argv[1]) == L"--directional-views" ||
                         std::wstring_view(argv[1]) == L"--directional-score" ||
                         std::wstring_view(argv[1]) == L"--visible-lid" ||
                         std::wstring_view(argv[1]) == L"--supported-views" ||
                         std::wstring_view(argv[1]) == L"--regional-views" ||
                         std::wstring_view(argv[1]) == L"--shutter-views" ||
                         std::wstring_view(argv[1]) == L"--lid-views" ||
                         std::wstring_view(argv[1]) == L"--reframed-views" ||
                         std::wstring_view(argv[1]) == L"--profile-views" ||
                         std::wstring_view(argv[1]) == L"--combined-recall" ||
                         std::wstring_view(argv[1]) == L"--combined-views" ||
                         std::wstring_view(argv[1]) == L"--trajectory-views" ||
                         std::wstring_view(argv[1]) == L"--component-views"))
            return reflectanceViews(argc, argv);
        if (argc > 1 && std::wstring_view(argv[1]) == L"--line-estimate") {
            if (argc < 4 || argc%2!=0)
                throw std::invalid_argument("Use --line-estimate aligned.png new-output [aligned2.png new-output2 ...]");
            cv::setNumThreads(1);
            for (int i=2;i<argc;i+=2) {
                if (fs::exists(argv[i+1])) throw std::invalid_argument("Use a new output directory.");
                auto raw=readPortrait(argv[i]);
                auto estimate=portrait_moments::lineEstimate(raw);
                auto v=portrait_moments::lineView(raw,estimate);
                publishPortraits(argv[i+1],v.image.empty()?1:2,[&](const fs::path& path,std::size_t n) {
                    writeImage(path,n==0?estimate:v.image);
                });
            }
            return 0;
        }
        if (argc > 1 && std::wstring_view(argv[1]) == L"--fit-structures") {
            if (argc != 4)
                throw std::invalid_argument("Use --fit-structures paired-directory new-bank.bin");
            cv::setNumThreads(1);
            portrait_moments::StructureBank::fit(argv[2], argv[3], readPortrait);
            return 0;
        }
        if (argc > 1 && std::wstring_view(argv[1]) == L"--structure-views")
            return sharpViews(argc, argv);
        if (argc > 1 && std::wstring_view(argv[1]) == L"--appearance-residuals") {
            if (argc < 4 || argc % 2 != 0)
                throw std::invalid_argument("Expected pairs of aligned portraits.");
            cv::setNumThreads(1);
            std::cout.precision(12);
            for (int i = 2; i < argc; i += 2) {
                const auto residual = portrait_moments::localAppearanceResiduals(
                    readPortrait(argv[i]), readPortrait(argv[i+1]));
                std::cout << (i-2)/2;
                for (const auto score : residual)
                    std::cout << ' ' << score;
                std::cout << '\n';
            }
            return 0;
        }
        if (argc > 1 && std::wstring_view(argv[1]) == L"--exposure-axes") {
            if (argc < 3)
                throw std::invalid_argument("Expected at least one aligned portrait.");
            cv::setNumThreads(1);
            std::cout.precision(12);
            for (int i = 2; i < argc; ++i) {
                const auto axes = portrait_moments::motionAxes(readPortrait(argv[i]));
                std::cout << i - 2;
                for (const auto& a : axes)
                    std::cout << ' ' << a.radians << ' ' << a.extentPixels << ' ' << a.strength;
                std::cout << '\n';
            }
            return 0;
        }
        if (argc > 1 && (std::wstring_view(argv[1]) == L"--exposure-detail" || std::wstring_view(argv[1]) == L"--fitted-views" ||
                         std::wstring_view(argv[1]) == L"--gradient-views" ||
                         std::wstring_view(argv[1]) == L"--light-views" ||
                         std::wstring_view(argv[1]) == L"--edge-views" ||
                         std::wstring_view(argv[1]) == L"--shutter-views" ||
                         std::wstring_view(argv[1]) == L"--level-views" ||
                         std::wstring_view(argv[1]) == L"--sharp-views" ||
                         std::wstring_view(argv[1]) == L"--sharp-cover" ||
                         std::wstring_view(argv[1]) == L"--sharp-screen-cover" ||
                         std::wstring_view(argv[1]) == L"--sharp-evidence" ||
                         std::wstring_view(argv[1]) == L"--sharp-color" ||
                         std::wstring_view(argv[1]) == L"--sharp-screen-color" ||
                         std::wstring_view(argv[1]) == L"--sharp-projected" ||
                         std::wstring_view(argv[1]) == L"--sharp-screen-projected" ||
                         std::wstring_view(argv[1]) == L"--sharp-screen-calibrated" ||
                         std::wstring_view(argv[1]) == L"--sharp-screen"))
            return sharpViews(argc, argv);
        const bool refine = argc > 1 && std::wstring_view(argv[1]) == L"--refine-sequence";
        const bool paired = argc > 1 && std::wstring_view(argv[1]) == L"--refine-exposure-pairs";
        const bool brackets = argc > 1 && (std::wstring_view(argv[1]) == L"--exposure-brackets" ||
                                           std::wstring_view(argv[1]) == L"--exposure-curved" ||
                                           std::wstring_view(argv[1]) == L"--exposure-states" ||
                                           std::wstring_view(argv[1]) == L"--moving-views" ||
                                           std::wstring_view(argv[1]) == L"--stationary-views" ||
                                           std::wstring_view(argv[1]) == L"--exposure-transport" ||
                                           std::wstring_view(argv[1]) == L"--exposure-calibrated");
        const bool adjust = brackets || (argc > 1 && std::wstring_view(argv[1]) == L"--exposure-contrast");
        const bool sequence = refine || paired || adjust;
        if ((adjust && argc < 6) || ((refine || paired) && argc < 7) || (refine && argc % 2 == 0) || (!sequence && argc < 5))
            throw std::invalid_argument("Use PortraitMoments.exe CPU|GPU graph.onnx portrait.png output [moment ...]\n"
                                        "or PortraitMoments.exe --exposure-detail|--fitted-views|--level-views|--shutter-views|--edge-views|--light-views|--gradient-views CPU|GPU exposure.onnx gfpgan.onnx aligned.png output [aligned2.png output2 ...]\n"
                                    "or --sharp-views|--sharp-screen|--sharp-cover|--sharp-screen-cover|--sharp-screen-calibrated|--sharp-projected|--sharp-screen-projected|--sharp-color|--sharp-screen-color|--sharp-evidence CPU|GPU exposure.onnx gfpgan.onnx landmarks.onnx aligned.png output\n"
                                        "or PortraitMoments.exe --exposure-contrast|--exposure-brackets|--exposure-calibrated|--exposure-transport|--exposure-curved|--exposure-states|--moving-views|--stationary-views CPU|GPU exposure.onnx portrait.png output [portrait2.png output2 ...]\n"
                                        "or PortraitMoments.exe --refine-sequence CPU|GPU sequence.onnx refinement.onnx "
                                        "[--additional-refinement graph.onnx ...] [--positions 1,3,5,7] "
                                        "portrait.png output [portrait2.png output2 ...]\n"
                                        "or PortraitMoments.exe --refine-exposure-pairs CPU|GPU sequence.onnx "
                                        "individual-edges.onnx [--all-pairings] [--additional-detail-levels] "
                                        "[--right-eye-detail] [--export-paired-anchors] [--quantile-detail model.xml landmarks.onnx] "
                                        "portrait.png output [portrait2.png output2 ...]");
        const std::wstring_view device(argv[sequence ? 2 : 1]);
        if (device != L"CPU" && device != L"GPU")
            throw std::invalid_argument("Expected CPU or GPU.");
        const std::string backend = device == L"CPU" ? "CPU" : "GPU";
        if (adjust)
            contrast(backend, argv, argc, brackets);
        else if (refine)
            refineSequence(backend, argv, argc);
        else if (paired)
            refineExposurePairs(backend, argv, argc);
        else
            produce(backend, argv[2], readPortrait(argv[3]), argv[4], moments(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
