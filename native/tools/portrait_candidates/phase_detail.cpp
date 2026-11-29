#include "phase_detail.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace portrait_selection {
namespace {

constexpr int image_side = 512;
constexpr int patch_side = 112;
constexpr int half_patch = patch_side / 2;
constexpr int half_spectrum = half_patch + 1;
constexpr int term_count = 6;

struct Region {
    int x, y;
    double x_sigma, y_sigma;
};

constexpr std::array<Region, 4> regions{{
    {180, 244, 29., 19.}, {328, 244, 29., 19.}, {256, 296, 32., 24.}, {256, 360, 41., 22.},
}};

std::vector<float> load_coefficients(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    std::array<char, 8> magic{};
    constexpr std::array<char, 8> expected{'V', 'A', 'P', 'H', 'S', '0', '1', '\0'};
    if (!stream.read(magic.data(), magic.size()) || magic != expected)
        throw std::invalid_argument("Expected a VAPHS01 phase detail coefficient file");
    std::vector<float> values(regions.size() * term_count * patch_side * half_spectrum * 2);
    if (!stream.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(float)) ||
        stream.peek() != std::char_traits<char>::eof() ||
        !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x) && std::abs(x) <= 64.f; }))
        throw std::invalid_argument("Invalid phase detail coefficients");
    return values;
}

cv::Mat luminance(const cv::Mat& image) {
    if (image.size() != cv::Size(image_side, image_side) || image.type() != CV_8UC3)
        throw std::invalid_argument("Expected aligned 512x512 BGR portraits");
    cv::Mat normalized, gray;
    image.convertTo(normalized, CV_32F, 1. / 255.);
    cv::cvtColor(normalized, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

cv::Mat quantized_luma(const cv::Mat& gray) {
    cv::Mat quantized, result;
    gray.convertTo(quantized, CV_8U, 255.);
    quantized.convertTo(result, CV_32F, 1. / 255.);
    return result;
}

struct PatchWindows {
    cv::Mat analysis;
    cv::Mat synthesis;
};

PatchWindows make_windows(const Region& region) {
    PatchWindows result{cv::Mat(patch_side, patch_side, CV_32F), cv::Mat(patch_side, patch_side, CV_32F)};
    std::array<double, patch_side> hann{};
    for (int i = 0; i < patch_side; ++i)
        hann[i] = .5 - .5 * std::cos((2. * std::numbers::pi * i) / (patch_side - 1));
    for (int y = 0; y < patch_side; ++y) {
        for (int x = 0; x < patch_side; ++x) {
            const double taper = std::sqrt(hann[y] * hann[x]);
            const double u = (x - half_patch) / region.x_sigma, v = (y - half_patch) / region.y_sigma;
            result.analysis.at<float>(y, x) = static_cast<float>(.12 + .88 * taper);
            result.synthesis.at<float>(y, x) = static_cast<float>(taper * std::exp(-.5 * (u * u + v * v)));
        }
    }
    return result;
}

cv::Mat patch_correction(const std::array<cv::Mat, term_count>& terms, const cv::Mat& window,
                         const float* coefficients) {
    cv::Mat sum = cv::Mat::zeros(patch_side, patch_side, CV_32FC2);
    for (const auto& term : terms) {
        cv::Mat transformed;
        cv::dft(term.mul(window), transformed, cv::DFT_COMPLEX_OUTPUT);
        for (int y = 0; y < patch_side; ++y) {
            const auto* feature = transformed.ptr<cv::Vec2f>(y);
            auto* target = sum.ptr<cv::Vec2f>(y);
            for (int x = 0; x < half_spectrum; ++x, coefficients += 2) {
                target[x][0] += feature[x][0] * coefficients[0] - feature[x][1] * coefficients[1];
                target[x][1] += feature[x][0] * coefficients[1] + feature[x][1] * coefficients[0];
            }
        }
    }
    for (int y = 0; y < patch_side; ++y) {
        const auto* mirrored = sum.ptr<cv::Vec2f>((patch_side - y) % patch_side);
        auto* target = sum.ptr<cv::Vec2f>(y);
        for (int x = half_spectrum; x < patch_side; ++x) {
            const auto bin = mirrored[patch_side - x];
            target[x] = {bin[0], -bin[1]};
        }
    }
    cv::Mat result;
    cv::dft(sum, result, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    cv::divide(result, window, result);
    return result;
}

} // namespace

cv::Mat enhance_phase_detail(const std::filesystem::path& coefficients, int phase, const cv::Mat& source,
                             const cv::Mat& mask, const cv::Mat& baseline, const std::array<cv::Mat, 4>& moments) {
    if (phase < 0 || phase >= static_cast<int>(moments.size()) || mask.size() != cv::Size(image_side, image_side) ||
        mask.type() != CV_8U || cv::countNonZero((mask != 0) & (mask != 255)) != 0)
        throw std::invalid_argument("Expected a phase in [0, 3] and a binary aligned 512x512 sensor mask");
    const auto weights = load_coefficients(coefficients);
    const auto raw = quantized_luma(luminance(source)), base = quantized_luma(luminance(baseline));
    std::array<cv::Mat, 4> gray;
    cv::Mat average = cv::Mat::zeros(base.size(), CV_32F);
    for (std::size_t i = 0; i < moments.size(); ++i) {
        gray[i] = luminance(moments[i]);
        average += gray[i];
    }
    average = quantized_luma(average * .25f);
    const auto current = quantized_luma(gray[phase]);
    const auto opposite = quantized_luma(gray[3 - phase]);
    const auto neighbor = quantized_luma(gray[phase ^ 1]);
    cv::Mat change = cv::Mat::zeros(base.size(), CV_32F), support = change.clone();
    constexpr std::size_t weight_stride = term_count * patch_side * half_spectrum * 2;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const auto& region = regions[i];
        const cv::Rect patch(region.x - half_patch, region.y - half_patch, patch_side, patch_side);
        const auto p = base(patch);
        const std::array<cv::Mat, term_count> terms{
            raw(patch) - p, current(patch) - p, opposite(patch) - current(patch),
            neighbor(patch) - current(patch), average(patch) - p, p - cv::mean(p)[0],
        };
        const auto windows = make_windows(region);
        const auto correction = patch_correction(terms, windows.analysis, weights.data() + i * weight_stride);
        auto local_change = change(patch), local_support = support(patch);
        local_change += correction.mul(windows.synthesis);
        local_support += windows.synthesis;
    }
    cv::Mat padded, distance;
    cv::copyMakeBorder(mask, padded, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::distanceTransform(padded, distance, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    auto result = baseline.clone();
    for (int y = 0; y < image_side; ++y) {
        auto* pixels = result.ptr<cv::Vec3b>(y);
        const auto* signal = change.ptr<float>(y);
        const auto* mass = support.ptr<float>(y);
        const auto* edges = distance.ptr<float>(y + 1) + 1;
        for (int x = 0; x < image_side; ++x) {
            const float alpha = std::clamp((edges[x] - 3.f) / 23.f, 0.f, 1.f);
            const auto color = pixels[x];
            const float darkest = std::min({color[0], color[1], color[2]}) / 255.f;
            const float brightest = std::max({color[0], color[1], color[2]}) / 255.f;
            const float delta = std::clamp(alpha * signal[x] / std::max(1.f, mass[x]),
                                           std::max(-.20f, -darkest), std::min(.20f, 1.f - brightest));
            for (int channel = 0; channel < 3; ++channel)
                pixels[x][channel] = cv::saturate_cast<unsigned char>((color[channel] / 255.f + delta) * 255.f);
        }
    }
    return result;
}

} // namespace portrait_selection
