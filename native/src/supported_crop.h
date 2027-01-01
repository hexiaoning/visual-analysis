#pragma once

#include "portrait_crop.h"

namespace visual::screen {

// Keep the interpolation footprint separate from synthetic border colours.
struct SupportedCrop {
    cv::Mat pixels;
    cv::Mat outside;
};

inline SupportedCrop supportedCrop(const cv::Mat& source, const cv::Matx23d& pose) {
    const cv::Size size{512, 512};
    auto pixels = portrait_crop::aligned(source, pose, size);
    cv::Mat support;
    cv::warpAffine(cv::Mat::ones(source.size(), CV_32F), support, pose, size);
    return {pixels, support < 1.f};
}

} // namespace visual::screen