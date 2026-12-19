#pragma once

#include <array>
#include <vector>
#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>

namespace portrait_moments {
using Changes = std::array<cv::Mat, 4>;

// Each map is a signed change in brightness relative to the single observation.
Changes inferChanges(const cv::Mat& raw, ov::InferRequest& request);
std::vector<cv::Mat> bracketViews(const cv::Mat& raw, const Changes& changes);
std::vector<cv::Mat> calibrateExposure(const cv::Mat& raw, const std::vector<cv::Mat>& views);
cv::Mat middleView(const cv::Mat& raw, const Changes& changes);
cv::Mat fuseContrast(const cv::Mat& raw, const Changes& changes, const cv::Mat& middle);
cv::Mat refineProfiles(const cv::Mat& raw, const cv::Mat& view, float amount);
}
