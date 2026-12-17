#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace portrait_shutter {
struct Motion {
    int dx, dy, length;
    double score;
};
struct Candidate {
    Motion motion;
    cv::Mat image;
};

// Integer observation, normalized to the part of the ray inside the frame.
cv::Mat capture(const cv::Mat& sharp, Motion motion);
// Returns an empty Mat iff the specified shutter cannot explain the codes.
cv::Mat project(const cv::Mat& observed, const cv::Mat& guide, Motion motion);
std::vector<Motion> estimate(const cv::Mat& observed);
std::vector<Candidate> restore(const cv::Mat& observed);
}  // namespace portrait_shutter