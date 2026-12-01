#include "block_portrait.h"
#include "../tools/portrait_candidates/appearance_cover.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace visual {
namespace {

constexpr int side = 512;

int blockSide(const cv::Mat& observation, BlockPortraitCamera camera) {
    if (observation.type() != CV_8UC3 || observation.rows != observation.cols ||
        observation.empty() || observation.rows > side || side % observation.rows != 0)
        throw std::invalid_argument("Expected a square low-resolution BGR portrait on a divisor of the 512-pixel grid");
    if (camera.gainNumerator < 1 || camera.gainNumerator > 1000000 ||
        camera.gainDenominator < 1 || camera.gainDenominator > 1000000 ||
        camera.offset < -255 || camera.offset > 255)
        throw std::invalid_argument("Invalid rational gain or offset for block-average portrait");
    return side / observation.rows;
}

struct SumRange { int low, high; };

std::array<SumRange, 256> sumRanges(int count, BlockPortraitCamera camera) {
    const int outside = 255 * count + 1;
    const auto cut = [&](int y) {
        const int64_t top = static_cast<int64_t>(2*(y-camera.offset)-1)*count*camera.gainDenominator;
        const int64_t bottom = 2LL*camera.gainNumerator;
        return static_cast<int>(std::clamp<int64_t>(top/bottom + (top%bottom > 0), 0, outside));
    };
    std::array<SumRange, 256> result{};
    for (int y = 0; y < 256; ++y)
        result[y] = {y == 0 ? 0 : cut(y), y == 255 ? outside-1 : cut(y+1)-1};
    return result;
}

void exactBlockChannel(cv::Mat& block, int channel, SumRange range, const cv::Mat& locked) {
    int sum = 0;
    int movable = 0;
    std::array<int, 256> histogram{};
    for (int y = 0; y < block.rows; ++y) {
        const auto* row = block.ptr<cv::Vec3b>(y);
        const auto* fixed = locked.empty() ? nullptr : locked.ptr<uchar>(y);
        for (int x = 0; x < block.cols; ++x) {
            const int sample = row[x][channel];
            sum += sample;
            if (!fixed || !fixed[x]) {
                ++histogram[sample];
                ++movable;
            }
        }
    }
    const int change = std::clamp(sum, range.low, range.high) - sum;
    if (change == 0)
        return;
    const int direction = change > 0 ? 1 : -1;
    int remaining = std::abs(change);
    int level = 0;
    // At each level, all pixels still able to move have the same marginal cost.
    for (; level < 255; ++level) {
        movable -= histogram[direction > 0 ? 255-level : level];
        if (remaining < movable)
            break;
        remaining -= movable;
    }
    for (int y = 0; y < block.rows; ++y) {
        auto* row = block.ptr<cv::Vec3b>(y);
        const auto* fixed = locked.empty() ? nullptr : locked.ptr<uchar>(y);
        for (int x = 0; x < block.cols; ++x) {
            if (fixed && fixed[x])
                continue;
            auto& sample = row[x][channel];
            const int capacity = direction > 0 ? 255-sample : sample;
            int amount = std::min(capacity, level);
            if (capacity > level && remaining > 0) {
                ++amount;
                --remaining;
            }
            sample = static_cast<uchar>(sample + direction*amount);
        }
    }
}

bool compatible(const cv::Mat& image, const cv::Mat& observed, int step,
                const std::array<SumRange, 256>& ranges) {
    for (int y = 0; y < observed.rows; ++y) {
        for (int x = 0; x < observed.cols; ++x) {
            const auto block = image(cv::Rect(x*step, y*step, step, step));
            const auto level = observed.at<cv::Vec3b>(y, x);
            const auto sums = cv::sum(block);
            for (int c = 0; c < 3; ++c) {
                const auto range = ranges[level[c]];
                if (sums[c] < range.low || sums[c] > range.high)
                    return false;
            }
        }
    }
    return true;
}

struct FaceProtection {
    cv::Mat locked, influence, blockInfluence;
};

FaceProtection protectFace(cv::Size measuredSize) {
    FaceProtection face;
    face.locked = cv::Mat::zeros(side, side, CV_8U);
    cv::ellipse(face.locked, {256, 286}, {148, 158}, 0., 0., 360., 255, cv::FILLED);
    cv::Mat outside;
    cv::bitwise_not(face.locked, outside);
    cv::Mat distance, taper, coarse;
    cv::distanceTransform(outside, distance, cv::DIST_L2, 5);
    distance *= 1.f / 29.f;
    cv::min(distance, 1., taper);
    cv::resize(taper, coarse, measuredSize, 0., 0., cv::INTER_AREA);
    cv::max(coarse, .08, coarse);
    cv::cvtColor(taper, face.influence, cv::COLOR_GRAY2BGR);
    cv::cvtColor(coarse, face.blockInfluence, cv::COLOR_GRAY2BGR);
    return face;
}

bool feasibleWithProtection(const cv::Mat& proposal, const cv::Mat& observed, int step,
                            const std::array<SumRange, 256>& ranges, const cv::Mat& locked) {
    for (int y = 0; y < observed.rows; ++y) {
        for (int x = 0; x < observed.cols; ++x) {
            const cv::Rect area(x*step, y*step, step, step);
            const auto mask = locked(area);
            const int fixedCount = cv::countNonZero(mask);
            if (!fixedCount)
                continue;
            const auto means = cv::mean(proposal(area), mask);
            const int capacity = (step*step-fixedCount)*255;
            const auto levels = observed.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c) {
                const int fixed = cvRound(means[c]*fixedCount);
                const auto range = ranges[levels[c]];
                if (range.low > fixed+capacity || range.high < fixed)
                    return false;
            }
        }
    }
    return true;
}

cv::Mat project(const cv::Mat& proposal, const cv::Mat& observed, int step,
                const std::array<SumRange, 256>& ranges, const FaceProtection& face) {
    if (compatible(proposal, observed, step, ranges))
        return proposal;
    if (!face.locked.empty() && !feasibleWithProtection(proposal, observed, step, ranges, face.locked))
        return {};
    const double divisor = step*step;
    cv::Mat lower(observed.size(), CV_32FC3), upper(observed.size(), CV_32FC3);
    for (int y = 0; y < observed.rows; ++y) {
        for (int x = 0; x < observed.cols; ++x) {
            const auto levels = observed.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c) {
                const auto range = ranges[levels[c]];
                const double margin = std::min(.25, (range.high-range.low)/divisor*.25);
                lower.at<cv::Vec3f>(y, x)[c] = static_cast<float>(range.low/divisor+margin);
                upper.at<cv::Vec3f>(y, x)[c] = static_cast<float>(range.high/divisor-margin);
            }
        }
    }
    cv::Mat original, corrected, coarse = cv::Mat::zeros(observed.size(), CV_32FC3);
    proposal.convertTo(original, CV_32F);
    corrected = original.clone();
    for (int iteration = 0; iteration < 64; ++iteration) {
        cv::Mat measured, limited, residual, smooth;
        cv::resize(corrected, measured, observed.size(), 0., 0., cv::INTER_AREA);
        cv::max(measured, lower, limited);
        cv::min(limited, upper, limited);
        cv::subtract(limited, measured, residual);
        if (cv::norm(residual, cv::NORM_INF) <= .025)
            break;
        if (!face.locked.empty())
            cv::divide(residual, face.blockInfluence, residual, .65);
        coarse += residual;
        cv::resize(coarse, smooth, proposal.size(), 0., 0., cv::INTER_LINEAR);
        if (!face.locked.empty())
            cv::multiply(smooth, face.influence, smooth);
        cv::add(original, smooth, corrected);
        cv::max(corrected, 0., corrected);
        cv::min(corrected, 255., corrected);
    }
    cv::Mat image(side, side, CV_8UC3);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            for (int c = 0; c < 3; ++c)
                image.at<cv::Vec3b>(y, x)[c] = static_cast<uchar>(std::floor(corrected.at<cv::Vec3f>(y, x)[c] + .5f));
        }
    }
    for (int y = 0; y < observed.rows; ++y) {
        for (int x = 0; x < observed.cols; ++x) {
            const cv::Rect area(x*step, y*step, step, step);
            cv::Mat block = image(area);
            const cv::Mat locked = face.locked.empty() ? cv::Mat{} : face.locked(area);
            const auto level = observed.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c)
                exactBlockChannel(block, c, ranges[level[c]], locked);
        }
    }
    return image;
}

float falloff(float x, float y, float width, float height) {
    const float weight = std::max(0.f, 1.f-(x/width)*(x/width)-(y/height)*(y/height));
    return weight*weight;
}

cv::Mat changeFeatures(const cv::Mat& guide, int eye, int nose, int mouth) {
    cv::Mat map(side, side, CV_32FC2), result;
    for (int row = 0; row < side; ++row) {
        for (int col = 0; col < side; ++col) {
            const float x = static_cast<float>(col), y = static_cast<float>(row);
            const float eyes = (y-231.f)*(falloff(x-198.f,y-231.f,52.f,32.f) +
                                          falloff(x-316.f,y-231.f,52.f,32.f));
            const float dx = .5f*nose*(x-257.f)*falloff(x-257.f,y-301.f,48.f,44.f) +
                             .24f*mouth*(x-258.f)*falloff(x-258.f,y-359.f,71.f,39.f);
            const float dy = .55f*eye*eyes + 7.f*mouth*falloff(x-258.f,y-356.f,64.f,39.f);
            map.at<cv::Point2f>(row, col) = {x+dx,y+dy};
        }
    }
    cv::remap(guide, result, map, cv::noArray(), cv::INTER_CUBIC, cv::BORDER_REFLECT_101);
    return result;
}

}

cv::Mat blockPortraitGuide(const cv::Mat& observation, BlockPortraitCamera camera) {
    const int step = blockSide(observation, camera);
    const auto ranges = sumRanges(step*step, camera);
    for (int y = 0; y < observation.rows; ++y) {
        for (int x = 0; x < observation.cols; ++x) {
            for (const auto level : observation.at<cv::Vec3b>(y, x).val) {
                if (ranges[level].low > ranges[level].high)
                    throw std::invalid_argument("Observation is impossible under the declared block-average camera");
            }
        }
    }
    const double inverseGain = double(camera.gainDenominator)/camera.gainNumerator;
    cv::Mat exposed, guide;
    observation.convertTo(exposed, CV_8U, inverseGain, -camera.offset*inverseGain);
    cv::resize(exposed, guide, {side, side}, 0., 0., cv::INTER_CUBIC);
    return guide;
}

std::vector<BlockPortraitCamera> proposeBlockPortraitGains(const cv::Mat& observation, int offset) {
    const int step = blockSide(observation, {1, 1, offset});
    std::array<bool, 256> present{};
    int highest = 0;
    for (int y = 0; y < observation.rows; ++y) {
        for (int x = 0; x < observation.cols; ++x) {
            for (const auto level : observation.at<cv::Vec3b>(y, x).val) {
                present[level] = true;
                highest = std::max(highest, static_cast<int>(level));
            }
        }
    }
    const auto mean = cv::mean(observation);
    const double acrossChannels = (mean[0]+mean[1]+mean[2])/3. - offset;
    constexpr int resolution = 32768;
    const int required = highest == 0 ? 1 : std::max(1, ((2*(highest-offset)-1)*resolution + 509) / 510);
    std::vector<BlockPortraitCamera> proposals;
    const auto add = [&](int numerator, int denominator) {
        const int divisor = std::gcd(numerator, denominator);
        const BlockPortraitCamera next{numerator/divisor, denominator/divisor, offset};
        if (std::any_of(proposals.begin(), proposals.end(), [&](const auto& earlier) {
            return earlier.gainNumerator == next.gainNumerator && earlier.gainDenominator == next.gainDenominator;
        })) return;
        const auto ranges = sumRanges(step*step, next);
        for (int y = 0; y < 256; ++y) {
            if (present[y] && ranges[y].low > ranges[y].high)
                return;
        }
        proposals.push_back(next);
    };
    add(1, 1);
    for (int brightness : {48, 96, 144, 192, 224})
        add(std::max(required, cvRound(acrossChannels*resolution/brightness)), resolution);
    if (proposals.empty())
        throw std::invalid_argument("No feasible block camera among the exposure hypotheses");
    return proposals;
}

BlockPortraitBank buildBlockPortraitBank(const cv::Mat& observation, BlockPortraitCamera camera,
                                         const PortraitVariants& anchors, double radius,
                                         const std::atomic<bool>& cancel, bool preserveInnerFace) {
    const int step = blockSide(observation, camera);
    const auto ranges = sumRanges(step*step, camera);
    const auto face = preserveInnerFace ? protectFace(observation.size()) : FaceProtection{};
    BlockPortraitBank result;
    std::vector<cv::Mat> photos;
    std::vector<std::string> names;
    for (const auto& [name, input] : anchors) {
        for (int eye : {0, -1, 1}) {
            for (int nose : {0, -1, 1}) {
                for (int mouth : {0, -1, 1}) {
                    if (cancel)
                        throw std::runtime_error("Block portrait restoration canceled");
                    const auto source = eye == 0 && nose == 0 && mouth == 0 ? input : changeFeatures(input, eye, nose, mouth);
                    auto output = project(source, observation, step, ranges, face);
                    if (output.empty()) {
                        ++result.incompatibleFace;
                        continue;
                    }
                    if (!compatible(output, observation, step, ranges))
                        throw std::logic_error("Block portrait failed exact camera replay");
                    if (!face.locked.empty() && cv::norm(output, source, cv::NORM_INF, face.locked) != 0.)
                        throw std::logic_error("Block portrait changed protected pixels");
                    photos.push_back(std::move(output));
                    names.push_back(name + "-" + std::to_string(eye+1) + std::to_string(nose+1) +
                                    std::to_string(mouth+1));
                }
            }
        }
    }
    result.generated = photos.size();
    if (photos.empty())
        return result;
    const auto cover = portrait_selection::cover_appearances(photos, radius);
    result.measuredRadius = *std::max_element(cover.distances.begin(), cover.distances.end());
    for (const auto index : cover.representatives)
        result.retained.emplace_back(names[index], photos[index]);
    return result;
}

}
