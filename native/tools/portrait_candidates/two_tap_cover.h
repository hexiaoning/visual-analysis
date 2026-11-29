#pragma once

#include <array>
#include <cstddef>
#include <opencv2/core.hpp>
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

} // namespace portrait_selection
