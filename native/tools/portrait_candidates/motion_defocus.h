#pragma once

#include <opencv2/core.hpp>

#include <optional>

namespace portrait_selection {

struct MotionDefocusOptions {
    cv::Point step;
    int samples = 0;
    double sigma = 0.;
    std::optional<double> sigma_y;
    int target_error = 0;
    int guide_limit = 0;
    int iterations = 0;
    cv::Mat mask;
    cv::Mat initial;
};

struct MotionDefocusResult {
    cv::Point step;
    cv::Rect portrait_region;
    cv::Mat canvas;
    cv::Mat replay;
    int measured_error = 0;
    int guide_error = 0;
    double replay_lower_bound = 0.;
};

MotionDefocusResult project_motion_defocus(const cv::Mat& observed, const cv::Mat& guide,
                                          const MotionDefocusOptions& options);

} // namespace portrait_selection
