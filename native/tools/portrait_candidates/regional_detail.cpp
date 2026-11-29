#include "regional_detail.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace portrait_selection {
namespace {
constexpr int side = 512;
// Frozen signed-detail fit. Each row corresponds to one of the four brightness offsets.
constexpr std::array<std::array<float, 7>, 4> coefficients{{
    {.0166551005f, .0272906851f, .0471495613f, .00723788235f, .00922985747f, .00645628199f, -.0197093058f},
    {-.042361211f, -.0447978191f, -.0492254719f, -.00285765831f, .00851083081f, -.00465448387f, .0110709546f},
    {.106230043f, .193792343f, .156969309f, .0216396675f, -.079017736f, -.0162646715f, -.000114613431f},
    {.255828142f, .109622583f, .141753644f, -.0119372495f, .0289669875f, .0735806748f, -.12342304f}
}};

using DirectionCoefficients = std::array<std::array<float, 4>, 4>;
constexpr DirectionCoefficients directional_profile{{
    {-.121925838f, -.0170892384f, .0384370424f, .1028888f},
    {-.203174993f, -.0926798359f, .0142419683f, .0835805237f},
    {.151283696f, .20726113f, .0463949516f, -.0129732806f},
    {-.117731757f, -.0179569516f, .0163873881f, .0482048504f}
}};
constexpr DirectionCoefficients directional_strong{{
    {.0870015547f, .155323476f, .0460427813f, .0652933493f},
    {-.181554988f, -.0594303161f, .0153798489f, .0750290826f},
    {.696270764f, .629614651f, .0435921922f, -.177252308f},
    {-.00857880153f, .0818802044f, .0135890143f, .0021638209f}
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

std::array<cv::Mat, 2> contour_orientation(const cv::Mat &luminance) {
    const auto local = blur(luminance, 1.15);
    cv::Mat dx, dy;
    cv::Sobel(local, dx, CV_32F, 1, 0, 3, .125);
    cv::Sobel(local, dy, CV_32F, 0, 1, 3, .125);
    auto u = cv::Mat(blur(dx.mul(dx), 2.5) - blur(dy.mul(dy), 2.5));
    auto v = cv::Mat(2.0 * blur(dx.mul(dy), 2.5));
    cv::Mat strength;
    cv::magnitude(u, v, strength);
    strength += .000016;
    cv::divide(u, strength, u);
    cv::divide(v, strength, v);
    return {u, v};
}

std::array<cv::Mat, 2> contour_curvature(const cv::Mat &luminance, const std::array<cv::Mat, 2> &orientation,
                                      double sigma) {
    const auto local = blur(luminance, sigma);
    cv::Mat xx, xy, yy;
    cv::Sobel(local, xx, CV_32F, 2, 0, 3, .25);
    cv::Sobel(local, xy, CV_32F, 1, 1, 3, .25);
    cv::Sobel(local, yy, CV_32F, 0, 2, 3, .25);
    const cv::Mat difference = xx - yy;
    const cv::Mat directional = orientation[0].mul(difference) + orientation[1].mul(xy, 2.0);
    const cv::Mat trace = xx + yy;
    // The orientation is stored as sine and cosine of twice the gradient angle.
    return {-.5 * (trace + directional), -.5 * (trace - directional)};
}

cv::Mat predict_directional(const cv::Mat &source, const cv::Mat &baseline, DirectionalStrength strength) {
    const auto orientation = contour_orientation(baseline);
    const auto fine = contour_curvature(baseline, orientation, .72);
    const auto middle = contour_curvature(baseline, orientation, 2.05);
    const cv::Mat base_band = blur(baseline, .65) - blur(baseline, 3.0);
    const cv::Mat source_band = blur(source, .65) - blur(source, 3.0);
    const auto base_energy = energy(base_band);
    const auto source_energy = energy(source_band);
    cv::Mat relative;
    cv::divide(source_energy, base_energy, relative);
    cv::log(relative, relative);
    relative *= .5;
    clip(relative, -1.8, 1.8);
    const std::array<cv::Mat, 3> features{
        local_correlation(base_band, source_band, base_energy, source_energy),
        relative / 1.8,
        blur(baseline, 4.0) * 2.0 - 1.0
    };
    const std::array<cv::Mat, 4> bands{fine[0], fine[1], middle[0] * 3.2, middle[1] * 3.2};
    const auto &weights = strength == DirectionalStrength::strong ? directional_strong : directional_profile;
    cv::Mat correction = cv::Mat::zeros(baseline.size(), CV_32F);
    for (size_t i = 0; i < bands.size(); ++i) {
        cv::Mat scale(baseline.size(), CV_32F, cv::Scalar(weights[i][0]));
        for (size_t j = 0; j < features.size(); ++j)
            cv::scaleAdd(features[j], weights[i][j + 1], scale, scale);
        correction += bands[i].mul(scale);
    }
    return correction;
}

float edge_weight(int coordinate, int start, int end) {
    return std::clamp(static_cast<float>(std::min(coordinate - start, end - coordinate)) / 36.0f, 0.0f, 1.0f);
}

void validate_input(const cv::Mat &valid, std::initializer_list<const cv::Mat *> images) {
    const cv::Size expected(side, side);
    for (const auto *image : images) {
        if (image->type() != CV_8UC3 || image->size() != expected)
            throw std::invalid_argument("Regional detail processing needs aligned 512x512 BGR images");
    }
    if (valid.type() != CV_8UC1 || valid.size() != expected ||
        cv::countNonZero((valid != 0) & (valid != 255)) != 0)
        throw std::invalid_argument("Regional detail processing needs a binary 512x512 sensor mask");
}

cv::Mat apply_correction(const cv::Mat &baseline, const cv::Mat &valid, const cv::Mat &correction, float max_correction) {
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

cv::Mat fuse_regional_detail(const cv::Mat &observation, const cv::Mat &valid, const cv::Mat &initial,
                             const cv::Mat &baseline, const cv::Mat &alternate, const cv::Mat &opposite) {
    validate_input(valid, {&observation, &initial, &baseline, &alternate, &opposite});
    const auto correction = predict(gray(observation), gray(initial), gray(baseline), gray(alternate), gray(opposite));
    return apply_correction(baseline, valid, correction, .047f);
}

cv::Mat enhance_directional_detail(const cv::Mat &observation, const cv::Mat &valid,
                                   const cv::Mat &baseline, DirectionalStrength strength) {
    validate_input(valid, {&observation, &baseline});
    const auto correction = predict_directional(gray(observation), gray(baseline), strength);
    return apply_correction(baseline, valid, correction, .065f);
}
}
