#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <array>

namespace portrait_shutter {
struct Motion {
    int dx, dy, length;
    double score;
};
struct Candidate {
    Motion motion;
    cv::Mat image;
};

enum class Support { WholeRay, Local };
// Local allows +/-24 codes within the selected segment and tapers the
// pixel budget to zero over 12 steps along the motion, locking the rest.
// Exact bounds on the sum in the selected rectangle, per BGR channel.
// The two witnesses attain every lower or every upper endpoint at once.
struct RegionRange {
    cv::Vec3i minimum{}, maximum{};
    cv::Mat darkest, brightest;
};
RegionRange regionRange(const cv::Mat& observed, const Candidate& seed, cv::Rect region,
                        Support support=Support::WholeRay);
// Construct a witness for any integer triple between the endpoints.
cv::Mat realizeSum(const cv::Mat& observed, const Candidate& seed, cv::Rect region,
                   cv::Vec3i target, Support support=Support::WholeRay);
std::vector<cv::Rect> featureRegions(Motion motion);
// The three local region sums are independently attainable on aligned faces.
cv::Mat featureWitness(const cv::Mat& observed, const Candidate& seed,
                       const std::array<cv::Vec3i,3>& totals);

// Integer observation, normalized to the part of the ray inside the frame.
cv::Mat capture(const cv::Mat& sharp, Motion motion);
// Returns an empty Mat iff the specified shutter cannot explain the codes.
cv::Mat project(const cv::Mat& observed, const cv::Mat& guide, Motion motion);
std::vector<Motion> estimate(const cv::Mat& observed);
std::vector<Candidate> restore(const cv::Mat& observed, bool refineLongMotion=false);
}  // namespace portrait_shutter