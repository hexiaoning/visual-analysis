#pragma once

#include <opencv2/core.hpp>
#include <array>
#include <span>

namespace portrait_selection {

enum class BandMotion { Gain, Compact, Wide, Crossed, Tangent };

std::array<cv::Mat, 4> canonical_face_masks();
std::array<cv::Mat, 4> translated_face_masks(std::span<const cv::Point2f> observed,
                                             std::span<const cv::Point2f> anchor);

cv::Mat move_detail_band(const cv::Mat& candidate, std::span<const cv::Point2f> observed,
                         std::span<const cv::Point2f> anchor, BandMotion mode, int phase);

} // namespace portrait_selection
