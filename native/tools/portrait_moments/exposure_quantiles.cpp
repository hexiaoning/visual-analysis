#include "exposure_quantiles.h"
#include "../portrait_candidates/band_motion.h"
#include "../portrait_candidates/short_exposure.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace portrait_moments {
namespace {

constexpr int side = 192;
constexpr std::size_t feature_count = 22;
using Color = std::array<cv::Mat, 3>;
using Detail = std::array<cv::Mat, 3>;

cv::Mat low(const cv::Mat& input, double sigma) {
    cv::Mat result;
    cv::GaussianBlur(input, result, {}, sigma, 0., cv::BORDER_REFLECT_101);
    return result;
}

Color color(const cv::Mat& input) {
    cv::Mat resized, floating;
    cv::resize(input, resized, {side, side}, 0., 0., cv::INTER_AREA);
    resized.convertTo(floating, CV_32FC3, 1. / 255.);
    Color channels;
    cv::split(floating, channels.data());
    return channels;
}

cv::Mat luma(const Color& rgb) {
    return .2126f * rgb[2] + .7152f * rgb[1] + .0722f * rgb[0];
}

cv::Mat gradients(const cv::Mat& image, int horizontal) {
    cv::Mat output;
    cv::Sobel(image, output, CV_32F, horizontal, 1 - horizontal, 3, .125);
    return output;
}

cv::Mat direction(const cv::Mat& x, const cv::Mat& y, const cv::Mat& a, const cv::Mat& b,
                  const cv::Mat& here, const cv::Mat& there) {
    cv::Mat denominator = here.mul(there);
    cv::max(denominator, 2e-5, denominator);
    cv::Mat result;
    cv::divide(x.mul(a) + y.mul(b), denominator, result);
    return result;
}

cv::Mat band(const cv::Mat& image, double fine, double coarse) {
    return low(image, fine) - low(image, coarse);
}

cv::Mat packedFeatures(const Color& raw, const Color& first, const Color& other, cv::Mat& sign) {
    const auto obs = luma(raw);
    const auto parent = luma(first);
    const auto sibling = luma(other);
    const auto op = low(obs, 1.2);
    const auto pp = low(parent, 1.2);
    const auto sp = low(sibling, 1.2);
    const auto source = band(obs, .43, 2.18);
    const auto base = band(parent, .43, 2.18);
    const auto mate = band(sibling, .43, 2.18);
    cv::compare(base, 0.f, sign, cv::CMP_GE);
    sign.convertTo(sign, CV_32F, 2. / 255., -1.);
    const auto dx = gradients(pp, 1), dy = gradients(pp, 0);
    const auto rx = gradients(op, 1), ry = gradients(op, 0);
    const auto mx = gradients(sp, 1), my = gradients(sp, 0);
    cv::Mat base_magnitude, source_magnitude, mate_magnitude, activity;
    cv::magnitude(dx, dy, base_magnitude);
    cv::magnitude(rx, ry, source_magnitude);
    cv::magnitude(mx, my, mate_magnitude);
    cv::sqrt(low(base.mul(base), 3.) + 1.e-7, activity);
    const std::array<cv::Mat, feature_count> channels{
        obs, parent, sibling, obs - parent, sibling - parent, source.mul(sign), cv::abs(base), mate.mul(sign),
        band(obs, .8, 4.4).mul(sign), band(parent, .8, 4.4).mul(sign), band(sibling, .8, 4.4).mul(sign),
        source_magnitude, base_magnitude, mate_magnitude,
        direction(dx, dy, rx, ry, base_magnitude, source_magnitude),
        direction(dx, dy, mx, my, base_magnitude, mate_magnitude), activity,
        low(cv::abs(parent - sibling), 2.2), first[2] - first[0], raw[2] - raw[0],
        cv::abs(dx) - cv::abs(dy), cv::abs(rx) - cv::abs(ry)};
    cv::Mat result;
    cv::merge(channels.data(), channels.size(), result);
    return result;
}

Detail renderQuantiles(const cv::Mat& photo, const cv::Mat& sign, const cv::Mat& prediction, const cv::Mat& gate) {
    Detail result;
    std::array<cv::Mat, 3> responses;
    cv::split(prediction, responses.data());
    for (std::size_t k = 0; k < responses.size(); ++k) {
        const cv::Mat edit = responses[k].mul(sign) * .035f;
        cv::Mat delta;
        cv::resize(edit - low(edit, 3.8), delta, photo.size(), 0., 0., cv::INTER_CUBIC);
        result[k].create(photo.size(), CV_8UC3);
        for (int y = 0; y < photo.rows; ++y) {
            const auto* original = photo.ptr<cv::Vec3b>(y);
            const auto* response = delta.ptr<float>(y);
            const auto* coverage = gate.ptr<float>(y);
            auto* output = result[k].ptr<cv::Vec3b>(y);
            for (int x = 0; x < photo.cols; ++x) {
                const auto& pixel = original[x];
                const int requested = cvRound(std::clamp(255.f * response[x] * coverage[x], -18.f, 18.f));
                const int offset = std::clamp(requested, -static_cast<int>(std::min({pixel[0],pixel[1],pixel[2]})),
                                              255 - std::max({pixel[0],pixel[1],pixel[2]}));
                for (int c = 0; c < 3; ++c)
                    output[x][c] = cv::saturate_cast<unsigned char>(pixel[c] + offset);
            }
        }
    }
    return result;
}

cv::Mat profile(const std::array<cv::Mat, 4>& masks, const std::array<float, 4>& strengths) {
    cv::Mat sum = cv::Mat::zeros(masks[0].size(), CV_32F);
    cv::Mat gate = sum.clone();
    for (const auto& mask : masks) {
        sum += mask;
        cv::max(gate, mask, gate);
    }
    cv::max(sum, 1.e-6, sum);
    cv::min(gate * 3.f, 1., gate);
    cv::Mat weights = cv::Mat::zeros(sum.size(), CV_32F);
    for (std::size_t i = 0; i < masks.size(); ++i) {
        cv::Mat region;
        cv::divide(masks[i], sum, region);
        weights += region * strengths[i];
    }
    return weights.mul(gate);
}

cv::Mat amplify(const Detail& banks, const cv::Mat& scale) {
    cv::Mat image(scale.size(), CV_8UC3);
    for (int y = 0; y < image.rows; ++y) {
        auto* output = image.ptr<cv::Vec3b>(y);
        const auto* lower = banks[0].ptr<cv::Vec3b>(y);
        const auto* middle = banks[1].ptr<cv::Vec3b>(y);
        const auto* upper = banks[2].ptr<cv::Vec3b>(y);
        const auto* field = scale.ptr<float>(y);
        for (int x = 0; x < image.cols; ++x) {
            const float strength = field[x];
            const auto target = strength < 0.f ? lower[x] : upper[x];
            for (int c = 0; c < 3; ++c) {
                const float edit = std::abs(strength) * (target[c] - middle[x][c]);
                output[x][c] = cv::saturate_cast<unsigned char>(middle[x][c] + std::clamp(edit,-24.f,24.f));
            }
        }
    }
    return image;
}

} // namespace

ExposureQuantiles::ExposureQuantiles(ov::Core& core, const std::filesystem::path& quantiles,
                                     const std::filesystem::path& landmarks, const std::string& device) {
    auto detail = core.compile_model(quantiles.wstring(), "CPU", ov::inference_num_threads(3),
                                     ov::hint::inference_precision(ov::element::f32));
    auto options = ov::AnyMap{ov::hint::inference_precision(ov::element::f32)};
    if (device == "CPU")
        options.emplace(ov::inference_num_threads.name(), 3);
    auto shape = core.compile_model(landmarks.wstring(), device, options);
    if (detail.input().get_shape() != ov::Shape{side * side, feature_count} ||
        detail.output().get_shape() != ov::Shape{side * side, 3} ||
        shape.input("pixels").get_shape() != ov::Shape{1, 3, 256, 256} ||
        shape.output("landmarks").get_shape() != ov::Shape{1, 98, 2} ||
        detail.input().get_element_type() != ov::element::f32 || detail.output().get_element_type() != ov::element::f32 ||
        shape.input("pixels").get_element_type() != ov::element::f32 ||
        shape.output("landmarks").get_element_type() != ov::element::f32)
        throw std::invalid_argument("Unexpected quantile or landmark model contract.");
    quantiles_ = detail.create_infer_request();
    landmarks_ = shape.create_infer_request();
    quantile_device_ = detail.get_property(ov::execution_devices).front();
    landmark_device_ = shape.get_property(ov::execution_devices).front();
}

std::array<cv::Point2f, 98> ExposureQuantiles::describe(const cv::Mat& face) {
    const cv::Matx23f crop(.8f, 0.f, -77.3f, 0.f, .8f, -117.3f);
    cv::Mat patch;
    cv::warpAffine(face, patch, crop, {256, 256}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    const auto blob = cv::dnn::blobFromImage(patch, 1. / 127.5, {256, 256}, cv::Scalar::all(127.5),
                                            false, false, CV_32F);
    std::copy_n(blob.ptr<float>(), blob.total(), landmarks_.get_tensor("pixels").data<float>());
    landmarks_.infer();
    const auto tensor = landmarks_.get_tensor("landmarks");
    const auto* decoded = tensor.data<const float>();
    std::array<cv::Point2f, 98> result;
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = {((decoded[2 * i] + 1.f) * 127.5f + 77.3f) / .8f,
                     ((decoded[2 * i + 1] + 1.f) * 127.5f + 117.3f) / .8f};
    return result;
}

QuantileExposureBanks ExposureQuantiles::generate(const cv::Mat& observed, const ExposureBank& anchors,
                                                    const ExposureBank& detailed) {
    const auto started = std::chrono::steady_clock::now();
    const auto raw_marks = describe(observed);
    const auto first_marks = describe(detailed.front());
    const auto masks = portrait_selection::translated_face_masks(raw_marks, first_marks);
    cv::Mat gate = masks[0].clone();
    for (const auto& mask : masks)
        cv::max(gate, mask, gate);
    cv::min(gate * 1.3f, 1., gate);
    const auto eyes = profile(masks, {2.6f, 2.6f, 1.15f, -.65f});
    const auto all = profile(masks, {1.8f, 1.8f, 1.8f, 1.8f});
    const auto raw = color(observed);
    std::array<Color, 4> colors;
    for (std::size_t i = 0; i < colors.size(); ++i)
        colors[i] = color(anchors[i]);
    QuantileExposureBanks result;
    for (std::size_t i = 0; i < colors.size(); ++i) {
        cv::Mat sign;
        const auto samples = packedFeatures(raw, colors[i], colors[3 - i], sign);
        std::copy_n(samples.ptr<float>(), samples.total() * samples.channels(),
                    quantiles_.get_input_tensor().data<float>());
        quantiles_.infer();
        auto prediction = quantiles_.get_output_tensor();
        auto* values = prediction.data<float>();
        if (!std::all_of(values, values + prediction.get_size(), [](float x) {return std::isfinite(x);}))
            throw std::runtime_error("Quantile detail returned nonfinite responses.");
        const cv::Mat columns(side, side, CV_32FC3, values);
        const auto detail = renderQuantiles(detailed[i], sign, columns, gate);
        result[0][i] = amplify(detail, eyes);
        const auto use_compact = [&](const cv::Mat& image) {
            return portrait_selection::move_detail_band(image, raw_marks, first_marks,
                                                        portrait_selection::BandMotion::Compact, static_cast<int>(i));
        };
        result[1][i] = use_compact(amplify(detail, all));
        result[2][i] = use_compact(detail[1]);
    }
    const portrait_selection::ShortExposurePair camera(1, 30, 5);
    constexpr std::array<std::array<int, 2>, 2> pairs{{{0, 3}, {1, 2}}};
    for (auto& bank : result) {
        for (const auto& [i, j] : pairs) {
            const auto projected = camera.project(observed, bank[i], bank[j], 2, 128);
            bank[i] = projected.first;
            bank[j] = projected.second;
        }
    }
    std::cout << "conditional-quantiles detail=" << quantile_device_ << " landmarks=" << landmark_device_ << " seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << '\n';
    return result;
}

} // namespace portrait_moments
