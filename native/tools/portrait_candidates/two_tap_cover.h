#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace portrait_selection {

struct TwoTapRepresentative {
    cv::Mat image;
    int radius;
};

struct TwoTapCover {
    cv::Point shift;
    cv::Size clear_size;
    cv::Mat first_witness;
    cv::Mat second_witness;
    int single_radius = 0;
    int minimum_budget_radius = 0;
    std::array<std::size_t, 256> independent_span_counts{};
    std::vector<TwoTapRepresentative> representatives;
};

// Non-wrapping, equally weighted taps with round-half-up quantization.
// An empty representative list means no RGB8 raster produces the observation.
TwoTapCover cover_two_tap(const cv::Mat& observed, cv::Point shift, int radius, unsigned maximum_count,
                         bool suppress_null_stripes = false);
cv::Mat replay_two_tap(const cv::Mat& clear, cv::Size sensor, cv::Point shift);

struct TwoTapContrast {
    cv::Rect positive;
    cv::Rect negative;
};

struct TwoTapContrastSample {
    cv::Mat image;
    std::int64_t value;
};

struct TwoTapContrastRange {
    std::int64_t minimum{};
    std::int64_t maximum{};
    std::int64_t anchor_value{};
    cv::Mat minimum_witness;
    cv::Mat maximum_witness;
    std::vector<TwoTapContrastSample> samples;
    std::int64_t cover_radius{};
};

struct TwoTapJointDirection {
    std::array<int, 4> signs;
    TwoTapContrastRange range;
};

struct TwoTapJointRadius {
    std::int64_t lower_bound;
    std::int64_t upper_bound;
};

struct TwoTapJointCover {
    std::vector<TwoTapJointDirection> directions;
    std::int64_t anchor_l1_radius{};
    TwoTapJointRadius axis_bank{};
    TwoTapJointRadius joint_bank{};
};

struct TwoTapContrastAudit {
    cv::Point shift;
    cv::Size clear_size;
    cv::Mat anchor;
    std::vector<TwoTapContrastRange> ranges;
    std::optional<TwoTapJointCover> joint;
};

// Contrast is the difference of the equal-area sums of (29 B + 150 G + 77 R).
// An empty anchor indicates that the declared exposure cannot produce the input.
TwoTapContrastAudit audit_two_tap_contrasts(const cv::Mat& observed, cv::Point shift,
                                           const std::vector<TwoTapContrast>& features, int maximum_deviation = 255,
                                           int subdivisions_per_side = 1, bool joint_cover = false);

} // namespace portrait_selection
