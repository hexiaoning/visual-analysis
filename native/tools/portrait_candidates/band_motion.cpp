#include "band_motion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace portrait_selection {
namespace {

constexpr int side = 512;
constexpr float pi = std::numbers::pi_v<float>;

struct RegionLayout {
    cv::Point2f center;
    cv::Point2f radius;
    int start;
    int end;
    int axis_start;
    int axis_end;
};

const std::array<RegionLayout, 4> layout{{
    {{.35f,.473f}, {.105f,.075f}, 60,68,60,64},
    {{.65f,.473f}, {.105f,.075f}, 68,76,68,72},
    {{.50f,.59f}, {.091f,.085f}, 51,60,0,0},
    {{.50f,.71f}, {.128f,.084f}, 76,96,76,82},
}};

struct Window {
    cv::Point2f center;
    cv::Point2f radius;
    cv::Point2f axis;
    float angle;
};

cv::Point2f average(std::span<const cv::Point2f> points, int first, int last) {
    cv::Point2f sum{};
    for (int i = first; i < last; ++i)
        sum += points[static_cast<size_t>(i)];
    return sum * (1.f / static_cast<float>(last - first));
}

Window make_window(std::span<const cv::Point2f> observed, std::span<const cv::Point2f> anchor,
                   const RegionLayout& spec, bool align_axis) {
    const cv::Point2f usual = spec.center * side - cv::Point2f(.5f, .5f);
    const auto center = average(observed, spec.start, spec.end);
    const auto comparison = average(anchor, spec.start, spec.end);
    cv::Point2f lo(std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
    cv::Point2f hi(-lo.x, -lo.y);
    for (int i = spec.start; i < spec.end; ++i) {
        const auto p = observed[static_cast<size_t>(i)];
        lo.x = std::min(lo.x, p.x);
        lo.y = std::min(lo.y, p.y);
        hi.x = std::max(hi.x, p.x);
        hi.y = std::max(hi.y, p.y);
    }
    const float spread = std::max(hi.x - lo.x, hi.y - lo.y);
    if (cv::norm(center - comparison) > 28. || cv::norm(center - usual) > 92. || spread < 9.f || spread > 155.f)
        return {usual, spec.radius * side, {1.f, 0.f}, 0.f};

    const auto adjusted = center * .83f + comparison * .17f;
    if (!align_axis)
        return {adjusted, spec.radius * side, {1.f, 0.f}, 0.f};

    const auto line = spec.axis_start == spec.axis_end
        ? average(observed, 68, 76) - average(observed, 60, 68)
        : observed[static_cast<size_t>(spec.axis_end)] - observed[static_cast<size_t>(spec.axis_start)];
    const float angle = std::clamp(std::fmod(std::atan2(line.y, line.x) + 1.5f * pi, pi) - .5f * pi, -.62f, .62f);
    const cv::Point2f axis(std::cos(angle), std::sin(angle));
    float lower = std::numeric_limits<float>::max();
    float upper = -lower;
    for (int i = spec.start; i < spec.end; ++i) {
        const float projected = (observed[static_cast<size_t>(i)] - center).dot(axis);
        lower = std::min(lower, projected);
        upper = std::max(upper, projected);
    }
    const float scale = std::clamp(std::sqrt((upper - lower) / std::max(15.f, spec.radius.x * side)), .82f, 1.18f);
    return {adjusted, {spec.radius.x * side * scale, spec.radius.y * side / scale}, axis, angle};
}

float weight(const Window& window, const cv::Point2f& point) {
    const auto d = point - window.center;
    const float u = d.dot(window.axis) / window.radius.x;
    const float v = d.dot(cv::Point2f(-window.axis.y, window.axis.x)) / window.radius.y;
    return std::pow(std::max(0.f, 1.f - (u * u + v * v)), 1.8f);
}

cv::Mat fill_mask(const Window& window) {
    cv::Mat mask(side, side, CV_32FC1);
    for (int y = 0; y < side; ++y) {
        auto* row = mask.ptr<float>(y);
        for (int x = 0; x < side; ++x)
            row[x] = weight(window, {static_cast<float>(x), static_cast<float>(y)});
    }
    return mask;
}

float displacement(BandMotion mode) {
    switch (mode) {
    case BandMotion::Gain: return 0.f;
    case BandMotion::Compact: return 1.35f;
    case BandMotion::Wide: return 3.25f;
    case BandMotion::Crossed: return 2.45f;
    case BandMotion::Tangent: return 2.20f;
    }
    throw std::invalid_argument("Invalid band motion mode");
}

cv::Mat gaussian(const cv::Mat& input, double sigma) {
    cv::Mat output;
    cv::GaussianBlur(input, output, {}, sigma, 0., cv::BORDER_REFLECT_101);
    return output;
}

void validate_shapes(std::span<const cv::Point2f> observed, std::span<const cv::Point2f> anchor) {
    if (observed.size() != 98 || anchor.size() != 98)
        throw std::invalid_argument("Expected two 98-point facial landmark arrays");
    for (auto shape : {observed, anchor}) {
        for (const auto p : shape) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::max(std::abs(p.x), std::abs(p.y)) > 4096.f)
                throw std::invalid_argument("Facial landmark coordinates are out of range");
        }
    }
}

} // namespace

std::array<cv::Mat, 4> canonical_face_masks() {
    std::array<cv::Mat, 4> regions;
    for (size_t i = 0; i < regions.size(); ++i) {
        const auto& spec = layout[i];
        regions[i] = fill_mask({spec.center * side - cv::Point2f(.5f, .5f), spec.radius * side,
                                {1.f, 0.f}, 0.f});
    }
    return regions;
}

std::array<cv::Mat, 4> translated_face_masks(std::span<const cv::Point2f> observed,
                                             std::span<const cv::Point2f> anchor) {
    validate_shapes(observed, anchor);
    std::array<cv::Mat, 4> regions;
    for (size_t i = 0; i < regions.size(); ++i)
        regions[i] = fill_mask(make_window(observed, anchor, layout[i], false));
    return regions;
}

cv::Mat move_detail_band(const cv::Mat& candidate, std::span<const cv::Point2f> observed,
                         std::span<const cv::Point2f> anchor, BandMotion mode, int phase) {
    if (candidate.size() != cv::Size(side, side) || candidate.type() != CV_8UC3 || phase < 0 || phase > 3)
        throw std::invalid_argument("Expected a 512x512 BGR candidate and phase 0 through 3");
    validate_shapes(observed, anchor);

    std::array<Window, 4> windows;
    std::array<cv::Point2f, 4> offsets;
    const float amount = displacement(mode);
    const float upper = phase & 1 ? -1.f : 1.f;
    const float lower = phase & 2 ? -1.f : 1.f;
    for (size_t i = 0; i < windows.size(); ++i) {
        windows[i] = make_window(observed, anchor, layout[i], true);
        const float angle = windows[i].angle + (mode == BandMotion::Tangent ? 0.f : .5f * pi);
        const float side_sign = mode == BandMotion::Crossed && i % 2 ? -1.f : 1.f;
        offsets[i] = cv::Point2f(std::cos(angle), std::sin(angle)) * (amount * (i < 2 ? upper : lower) * side_sign);
    }

    cv::Mat gate(side, side, CV_32F), map(side, side, CV_32FC2);
    for (int y = 0; y < side; ++y) {
        auto* coverage = gate.ptr<float>(y);
        auto* position = map.ptr<cv::Point2f>(y);
        for (int x = 0; x < side; ++x) {
            const cv::Point2f point(static_cast<float>(x), static_cast<float>(y));
            cv::Point2f weighted{};
            float sum = 0.f, maximum = 0.f;
            for (size_t i = 0; i < windows.size(); ++i) {
                const float value = weight(windows[i], point);
                weighted += offsets[i] * value;
                sum += value;
                maximum = std::max(maximum, value);
            }
            coverage[x] = std::min(1.f, maximum * 1.65f);
            position[x] = point + weighted * (coverage[x] / std::max(.001f, sum));
        }
    }

    cv::Mat gray, luma;
    cv::cvtColor(candidate, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(luma, CV_32F);
    const cv::Mat band = gaussian(luma, .55) - gaussian(luma, 2.45);
    cv::Mat moved;
    if (mode == BandMotion::Gain)
        moved = band;
    else
        cv::remap(band, moved, map, {}, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    cv::Mat change = 1.23f * moved - band;
    change -= .55f * gaussian(change, 2.9);

    cv::Mat output = candidate.clone();
    for (int y = 0; y < side; ++y) {
        auto* colors = output.ptr<cv::Vec3b>(y);
        const auto* weights = gate.ptr<float>(y);
        const auto* values = change.ptr<float>(y);
        for (int x = 0; x < side; ++x) {
            if (weights[x] == 0.f)
                continue;
            auto& p = colors[x];
            const int minimum = std::min({p[0], p[1], p[2]});
            const int maximum = std::max({p[0], p[1], p[2]});
            const int shift = cvRound(std::clamp(weights[x] * values[x], -22.f, 22.f));
            const int applied = std::clamp(shift, -minimum, 255 - maximum);
            for (int c = 0; c < 3; ++c)
                p[c] = static_cast<unsigned char>(p[c] + applied);
        }
    }
    return output;
}

} // namespace portrait_selection
