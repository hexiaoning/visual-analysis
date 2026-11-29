#pragma once

#include <opencv2/core/mat.hpp>

namespace portrait_selection {

double measure_color_displacement(const cv::Mat& first, const cv::Mat& second);

} // namespace portrait_selection
