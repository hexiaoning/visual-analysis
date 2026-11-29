#pragma once

#include <opencv2/core.hpp>

namespace portrait_selection {
cv::Mat fuse_regional_detail(const cv::Mat &observation, const cv::Mat &valid, const cv::Mat &initial,
                             const cv::Mat &baseline, const cv::Mat &alternate, const cv::Mat &opposite);

enum class DirectionalStrength { profile, strong };

cv::Mat enhance_directional_detail(const cv::Mat &observation, const cv::Mat &valid,
                                   const cv::Mat &baseline, DirectionalStrength strength);
}
