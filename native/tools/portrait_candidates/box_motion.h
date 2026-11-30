#pragma once

#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace portrait_selection {

struct BoxMotionCanvas {
    cv::Point step;
    int samples;
    cv::Rect sensor;
    cv::Size clear_size;

    BoxMotionCanvas(cv::Size size, cv::Point direction, int count);
};

struct BoxMotionResult {
    cv::Point step;
    cv::Size clear_size;
    cv::Mat image;
    cv::Mat guide;
    int guide_radius = 0;
    bool used_opencl = false;
    int replay_radius = 0;
};

struct BoxMotionOptions {
    cv::Mat guide;
    cv::Mat guide_observation;
    std::optional<int> capture_error_limit;
    std::optional<int> guide_error_limit;
    cv::Mat guide_mask;
};

struct BoxMotionHypothesis {
    cv::Point step;
    int samples;
    double spectral_evidence;
};

// Exclude models that contradict consecutive-window bounds, then rank by the
// box kernel's spectral pattern. Remaining models still require exact solving.
std::vector<BoxMotionHypothesis> rank_box_motion(const cv::Mat& observed, int maximum_step, int maximum_samples,
                                               int capture_error_limit = 0);

// The guide, if supplied, spans the entire clear canvas and has type RGB8.
BoxMotionResult reconstruct_box_motion(const cv::Mat& observed, cv::Point step, int samples,
                                       const BoxMotionOptions& options = {});
cv::Mat replay_box_motion(const cv::Mat& clear, cv::Size sensor, cv::Point step, int samples);

} // namespace portrait_selection
