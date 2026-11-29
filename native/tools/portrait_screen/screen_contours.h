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
};

ScreenContourProjection projectScreenContours(const cv::Mat& observed, const cv::Mat& guide, const cv::Mat& donor);

}
