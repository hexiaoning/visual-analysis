#pragma once

#include <array>
#include <optional>

#include <opencv2/core.hpp>

namespace visual::screen {

struct ContourCamera {
    double sigma;
    double x;
    double y;
};

struct ScreenContourProjection {
    cv::Mat guided;
    cv::Mat projected;
    std::optional<std::array<ContourCamera, 2>> cameras;
    std::array<cv::Mat, 2> intermediate;
};

ScreenContourProjection projectScreenContours(const cv::Mat& observed, const cv::Mat& guide, const cv::Mat& donor,
                                              bool retainIntermediate = false);

struct CoherentContourTransfer {
    cv::Mat image;
    bool usedOpenCl{};
};

CoherentContourTransfer transferCoherentContours(const cv::Mat& anchor, const cv::Mat& observed, const cv::Mat& donor);

}
