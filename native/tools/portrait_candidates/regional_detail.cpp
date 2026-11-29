#include "regional_detail.h"

#include <algorithm>
#include <array>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace portrait_selection {
namespace {
constexpr int side = 512;
constexpr float max_correction = .047f;
// Frozen signed-detail fit. Each row corresponds to one of the four brightness offsets.
constexpr std::array<std::array<float, 7>, 4> coefficients{{
    {.0166551005f, .0272906851f, .0471495613f, .00723788235f, .00922985747f, .00645628199f, -.0197093058f},
    {-.042361211f, -.0447978191f, -.0492254719f, -.00285765831f, .00851083081f, -.00465448387f, .0110709546f},
    {.106230043f, .193792343f, .156969309f, .0216396675f, -.079017736f, -.0162646715f, -.000114613431f},
    {.255828142f, .109622583f, .141753644f, -.0119372495f, .0289669875f, .0735806748f, -.12342304f}
}};

cv::Mat blur(const cv::Mat &source, double sigma) {
    cv::Mat result;
    cv::GaussianBlur(source, result, {}, sigma, sigma, cv::BORDER_REFLECT_101);
    return result;
}

cv::Mat band(const cv::Mat &source) {
    return blur(source, .8) - blur(source, 3.0);
}

cv::Mat energy(const cv::Mat &source) {
    return blur(source.mul(source), 5.0) + .00005;
}

void clip(cv::Mat &source, double low, double high) {
    cv::max(source, low, source);
    cv::min(source, high, source);
}

cv::Mat local_correlation(const cv::Mat &first, const cv::Mat &second,
                          const cv::Mat &first_energy, const cv::Mat &second_energy) {
    cv::Mat scale;
    cv::sqrt(first_energy.mul(second_energy), scale);
    cv::Mat response;
    cv::divide(blur(first.mul(second), 5.0), scale, response);
    clip(response, -1.0, 1.0);
    return response;
}

cv::Mat relative_energy(const cv::Mat &first, const cv::Mat &second) {
    cv::Mat relative;
    cv::divide(first, second, relative);
    cv::log(relative, relative);
    clip(relative, -2.5, 2.5);
    return relative * .4;
}

cv::Mat gray(const cv::Mat &image) {
    cv::Mat normalized, luminance;
    image.convertTo(normalized, CV_32F, 1.0 / 255.0);
    cv::cvtColor(normalized, luminance, cv::COLOR_BGR2GRAY);
    return luminance;
}

cv::Mat predict(const cv::Mat &observation, const cv::Mat &initial, const cv::Mat &baseline,
                const cv::Mat &alternate, const cv::Mat &opposite) {
    const auto source_band = band(observation);
    const auto baseline_band = band(baseline);
    const auto opposite_band = band(opposite);
    const auto source_energy = energy(source_band);
    const auto baseline_energy = energy(baseline_band);
    const auto opposite_energy = energy(opposite_band);
    cv::Mat disagreement;
    cv::divide(energy(band(alternate - initial)), baseline_energy, disagreement);
    cv::sqrt(disagreement, disagreement);
    clip(disagreement, 0.0, 2.0);

    const std::array<cv::Mat, 6> features{
        local_correlation(source_band, baseline_band, source_energy, baseline_energy),
        local_correlation(opposite_band, baseline_band, opposite_energy, baseline_energy),
        relative_energy(source_energy, baseline_energy),
        relative_energy(opposite_energy, baseline_energy),
        disagreement * .5,
        blur(baseline, 4.0) * 2.0 - 1.0
    };
    const cv::Mat initial_offset = initial - baseline;
    const cv::Mat alternate_offset = alternate - baseline;
    const std::array<cv::Mat, 4> offsets{
        initial_offset - blur(initial_offset, 7.0),
        alternate_offset - blur(alternate_offset, 7.0),
        baseline_band,
        source_band - baseline_band
    };
    cv::Mat correction = cv::Mat::zeros(baseline.size(), CV_32F);
    for (size_t i = 0; i < offsets.size(); ++i) {
        cv::Mat weight(baseline.size(), CV_32F, cv::Scalar(coefficients[i][0]));
        for (size_t j = 0; j < features.size(); ++j)
            cv::scaleAdd(features[j], coefficients[i][j + 1], weight, weight);
        correction += offsets[i].mul(weight);
    }
    return correction;
}

float edge_weight(int coordinate, int start, int end) {
    return std::clamp(static_cast<float>(std::min(coordinate - start, end - coordinate)) / 36.0f, 0.0f, 1.0f);
}
}

cv::Mat fuse_regional_detail(const cv::Mat &observation, const cv::Mat &valid, const cv::Mat &initial,
                             const cv::Mat &baseline, const cv::Mat &alternate, const cv::Mat &opposite) {
    const cv::Size expected(side, side);
    for (const auto *image : {&observation, &initial, &baseline, &alternate, &opposite}) {
        if (image->type() != CV_8UC3 || image->size() != expected)
            throw std::invalid_argument("Regional detail fusion needs aligned 512x512 BGR images");
    }
    if (valid.type() != CV_8UC1 || valid.size() != expected ||
        cv::countNonZero((valid != 0) & (valid != 255)) != 0)
        throw std::invalid_argument("Regional detail fusion needs a binary 512x512 sensor mask");

    const auto correction = predict(gray(observation), gray(initial), gray(baseline), gray(alternate), gray(opposite));
    cv::Mat within_sensor;
    cv::erode(valid, within_sensor, cv::getStructuringElement(cv::MORPH_RECT, {35, 35}), {-1, -1}, 1,
              cv::BORDER_CONSTANT, cv::Scalar(0));

    cv::Mat result = baseline.clone();
    for (int y = 87; y < 454; ++y) {
        const float vertical = edge_weight(y, 86, 454);
        const auto *eligible = within_sensor.ptr<unsigned char>(y);
        const auto *change = correction.ptr<float>(y);
        auto *pixel = result.ptr<cv::Vec3b>(y);
        for (int x = 89; x < 424; ++x) {
            if (eligible[x] == 0)
                continue;
            const float fade = edge_weight(x, 88, 424) * vertical;
            const auto &bgr = pixel[x];
            const float lo = static_cast<float>(std::min({bgr[0], bgr[1], bgr[2]})) / 255.0f;
            const float hi = static_cast<float>(std::max({bgr[0], bgr[1], bgr[2]})) / 255.0f;
            // Apply one signed brightness correction to all three channels.
            const float delta = std::clamp(change[x] * fade, std::max(-max_correction, -lo),
                                          std::min(max_correction, 1.0f - hi));
            for (int channel = 0; channel < 3; ++channel) {
                const float value = static_cast<float>(bgr[channel]) / 255.0f + delta;
                pixel[x][channel] = cv::saturate_cast<unsigned char>(value * 255.0f);
            }
        }
    }
    return result;
}
}
