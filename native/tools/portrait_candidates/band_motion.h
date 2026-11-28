#pragma once

#include <opencv2/core.hpp>
#include <span>

namespace portrait_selection {

enum class BandMotion { Gain, Compact, Wide, Crossed, Tangent };

cv::Mat move_detail_band(const cv::Mat& candidate, std::span<const cv::Point2f> observed,
                         std::span<const cv::Point2f> anchor, BandMotion mode, int phase);

} // namespace portrait_selection
