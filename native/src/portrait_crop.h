#pragma once

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace visual::portrait_crop {

// Fill only holes. The fourth channel is the weight of actual camera samples.
// Coarse estimates never replace a supported sample, at any pyramid level.
inline void extend(cv::Mat& samples) {
    if (samples.total() == 1)
        return;
    cv::Mat coarse;
    cv::pyrDown(samples, coarse, {}, cv::BORDER_REPLICATE);
    extend(coarse);
    cv::Mat expanded;
    cv::pyrUp(coarse, expanded, samples.size());
    for (int y = 0; y < samples.rows; ++y) {
        auto* dst = samples.ptr<cv::Vec4f>(y);
        const auto* src = expanded.ptr<cv::Vec4f>(y);
        for (int x = 0; x < samples.cols; ++x) {
            if (dst[x][3] == 0.f)
                dst[x] = src[x];
        }
    }
}

// This is model context, never additional evidence. The affine maps camera
// pixels to crop coordinates. Do not reflect eyes or mouths into the padding.
inline cv::Mat aligned(const cv::Mat& source, cv::InputArray affine, cv::Size size,
                       int interpolation = cv::INTER_LINEAR) {
    if (source.empty() || source.type() != CV_8UC3 || size.width < 1 || size.height < 1 ||
        (interpolation != cv::INTER_LINEAR && interpolation != cv::INTER_CUBIC))
        throw std::invalid_argument("Expected a BGR8 portrait crop.");
    cv::Matx23d m;
    const auto transform = affine.getMat();
    if (transform.size() != cv::Size(3, 2) || transform.channels() != 1 || !cv::checkRange(transform))
        throw std::invalid_argument("Invalid portrait affine.");
    transform.convertTo(m, CV_64F);
    if (std::abs(m(0,0)*m(1,1)-m(0,1)*m(1,0)) < 1e-14)
        throw std::invalid_argument("Singular portrait affine.");
    cv::Matx23d inverse;
    cv::invertAffineTransform(m, inverse);
    cv::Mat crop;
    cv::warpAffine(source, crop, affine, size, interpolation, cv::BORDER_REPLICATE);
    auto observed = [&](int x, int y) {
        const double u = inverse(0,0)*x + inverse(0,1)*y + inverse(0,2);
        const double v = inverse(1,0)*x + inverse(1,1)*y + inverse(1,2);
        // warpAffine quantizes the sampling grid. Keep even fractional boundary
        // samples which round onto the last camera pixel.
        constexpr double eps = 1. / static_cast<double>(cv::INTER_TAB_SIZE);
        return u >= -eps && v >= -eps && u <= source.cols-1+eps && v <= source.rows-1+eps;
    };
    if (observed(0, 0) && observed(0, size.height-1) &&
        observed(size.width-1, 0) && observed(size.width-1, size.height-1))
        return crop;

    cv::Mat samples(size, CV_32FC4, cv::Scalar::all(0));
    bool any = false;
    for (int y = 0; y < size.height; ++y) {
        const auto* row = crop.ptr<cv::Vec3b>(y);
        auto* dst = samples.ptr<cv::Vec4f>(y);
        for (int x = 0; x < size.width; ++x) {
            if (observed(x, y)) {
                const auto& p = row[x];
                dst[x] = cv::Vec4f(p[0], p[1], p[2], 1.f);
                any = true;
            }
        }
    }
    if (!any)
        throw std::invalid_argument("Portrait crop misses the source image.");
    extend(samples);
    for (int y = 0; y < size.height; ++y) {
        auto* row = crop.ptr<cv::Vec3b>(y);
        const auto* src = samples.ptr<cv::Vec4f>(y);
        for (int x = 0; x < size.width; ++x) {
            if (!observed(x, y) && src[x][3] > 0.f) {
                for (int c = 0; c < 3; ++c)
                    row[x][c] = cv::saturate_cast<uchar>(src[x][c] / src[x][3]);
            }
        }
    }
    return crop;
}
} // namespace visual::portrait_crop
