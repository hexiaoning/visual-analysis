#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <span>
#include <string_view>

namespace portrait_selection {

using ExposurePhases = std::array<cv::Mat, 4>;
using RegionResponses = std::array<float, 4>;
using FoldResponses = std::array<RegionResponses, 2>;

struct DiscreteExposure {
    std::array<FoldResponses, 2> evidence;
    std::array<ExposurePhases, 4> alternatives;
    std::array<std::array<RegionResponses, 2>, 4> weights;
    static constexpr std::array<std::string_view, 4> patterns{"000", "011", "101", "110"};
};

// Both phase families are derived from the same observation. Pairs (0, 3) and
// (1, 2) must have identical channel sums between families.
DiscreteExposure enumerate_local_exposures(const cv::Mat& observation, const ExposurePhases& fixed,
                                            const ExposurePhases& shifted, std::span<const cv::Point2f> observed,
                                            std::span<const cv::Point2f> anchor);

DiscreteExposure generate_local_exposures(const cv::Mat& observation, const ExposurePhases& seeds,
                                          std::span<const cv::Point2f> observed, std::span<const cv::Point2f> anchor,
                                          const RegionResponses& motion_caps);

} // namespace portrait_selection
