#pragma once

#include <array>
#include <optional>
#include <vector>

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

struct ScreenContourEvidence {
    std::array<double, 4> parts;
    double weakest;
};

std::vector<ScreenContourEvidence> scoreScreenContours(const cv::Mat& guide, const std::vector<cv::Mat>& candidates);

CoherentContourTransfer boostObservedPortraitEdges(const cv::Mat& guide, const cv::Mat& candidate,
                                                    double strength, bool preferOpenCl,
                                                    std::optional<unsigned> partMask = std::nullopt);

cv::Mat retainScreenPartStructure(const cv::Mat& previous, const cv::Mat& candidate, std::size_t part);

}
