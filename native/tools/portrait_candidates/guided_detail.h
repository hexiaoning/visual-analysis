#pragma once

#include <opencv2/core/mat.hpp>

namespace portrait_selection {

struct GuidedDetail {
    cv::Mat warped;
    cv::Mat adjusted;
    double cycle_support;
    double contrast_support;
    double peak_displacement;
};

GuidedDetail transfer_guided_detail(const cv::Mat& donor, const cv::Mat& guide);

enum class LocalContrastMode { Range, Edge };

cv::Mat constrain_candidate_contrast(const cv::Mat& observation, const cv::Mat& center,
                                     const cv::Mat& amplified, LocalContrastMode mode);

}
