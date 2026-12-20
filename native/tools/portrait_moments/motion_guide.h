#pragma once
#include <opencv2/core.hpp>

namespace portrait_moments {
struct DirectionalInput {
    cv::Mat pixels;
    cv::Matx23d transform;
    double gain;
    double anisotropy;
};

// Compress along the weakest gradient axis, preserving cross-axis features.
DirectionalInput motionInput(const cv::Mat& portrait, double along = .18);
cv::Mat motionGuide(const cv::Mat& pixels);
cv::Mat motionResidual(const cv::Mat& portrait, const DirectionalInput& input, const cv::Mat& prediction);
}
