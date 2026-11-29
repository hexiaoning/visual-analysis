#pragma once

#include <array>
#include <filesystem>
#include <opencv2/core/mat.hpp>

namespace portrait_selection {

cv::Mat enhance_phase_detail(const std::filesystem::path& coefficients, int phase, const cv::Mat& source,
                             const cv::Mat& sensor_mask, const cv::Mat& baseline,
                             const std::array<cv::Mat, 4>& moments);

} // namespace portrait_selection
