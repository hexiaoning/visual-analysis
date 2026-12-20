#pragma once
#include <opencv2/core.hpp>
#include <array>

namespace portrait_moments {
// Luminance residuals for two levels of gradient transfer. Inputs are
// aligned floating point planes in 8-bit intensity units.
std::array<cv::Mat, 2> gradientCorrections(const cv::Mat& anchor, const cv::Mat& aligned);
}
