#pragma once

#include <array>
#include <vector>
#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>

namespace portrait_moments {
using Changes = std::array<cv::Mat, 4>;

// Image-left eye, image-right eye, nose, mouth. Direction is modulo pi.
// Strength measures directional response and is not a probability.
struct MotionAxis {
    double radians{};
    double extentPixels{};
    double strength{};
};
std::array<MotionAxis, 4> motionAxes(const cv::Mat& raw);
std::vector<cv::Mat> transportExposure(const cv::Mat& raw, const std::vector<cv::Mat>& views);

struct ComponentTrack {
    cv::Mat middle;  // contrast-adjusted exposure centre, BGR8
    cv::Mat drift;   // half the signed difference of the two extreme times, float luma
};
ComponentTrack componentTrack(const cv::Mat& raw, ov::InferRequest& request);
std::vector<cv::Mat> exposureStates(const cv::Mat& raw, const Changes& changes, const ComponentTrack& track);

// Each map is a signed change in brightness relative to the single observation.
std::array<cv::Mat,2> componentPair(const cv::Mat& raw, ov::InferRequest& request);
cv::Mat componentExposure(const cv::Mat& raw, ov::InferRequest& request, bool compressed);
Changes inferChanges(const cv::Mat& raw, ov::InferRequest& request);
std::vector<cv::Mat> curvedExposure(const cv::Mat& raw, const Changes& changes);
std::vector<cv::Mat> bracketViews(const cv::Mat& raw, const Changes& changes);
std::vector<cv::Mat> calibrateExposure(const cv::Mat& raw, const std::vector<cv::Mat>& views);
cv::Mat middleView(const cv::Mat& raw, const Changes& changes);
cv::Mat fuseContrast(const cv::Mat& raw, const Changes& changes, const cv::Mat& middle);
cv::Mat refineProfiles(const cv::Mat& raw, const cv::Mat& view, float amount);
}
