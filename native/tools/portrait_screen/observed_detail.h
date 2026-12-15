#pragma once

#include <string_view>

#include <opencv2/core.hpp>

namespace visual::screen {

struct ObservedDetail {
    cv::Mat image;
    std::string_view route;
    bool usedOpenCl{};
};

// Input is a single aligned 512x512 BGR8 crop. No model prediction is required.
ObservedDetail observedDetail(const cv::Mat& input, bool preferGpu);

}  // namespace visual::screen
