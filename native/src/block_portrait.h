#pragma once

#include <atomic>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace visual {

struct BlockPortraitCamera {
    int gainNumerator{1};
    int gainDenominator{1};
    int offset{};
};

using PortraitVariants = std::vector<std::pair<std::string, cv::Mat>>;

struct BlockPortraitBank {
    PortraitVariants retained;
    size_t generated{};
    double measuredRadius{};
    size_t incompatibleFace{};
};

struct BlockPortraitGuide {
    cv::Mat pixels;
    size_t recoveredHighlightChannels{};
};

BlockPortraitGuide blockPortraitGuide(const cv::Mat& observation, BlockPortraitCamera camera,
                                     bool recoverHighlights = false);
std::vector<BlockPortraitCamera> proposeBlockPortraitGains(const cv::Mat& observation, int offset,
                                                         bool sweep = false);
PortraitVariants inferBlockPortraitAnchors(const cv::Mat& guide, const std::filesystem::path& models,
                                          bool includePcflow, bool preferGpu, const std::atomic<bool>& cancel);
std::vector<PortraitVariants> inferBlockPortraitAnchorSets(const std::vector<cv::Mat>& guides,
                                                           const std::filesystem::path& models, bool includePcflow,
                                                           bool preferGpu, const std::atomic<bool>& cancel);
BlockPortraitBank buildBlockPortraitBank(const cv::Mat& observation, BlockPortraitCamera camera,
                                         const PortraitVariants& anchors, double radius,
                                         const std::atomic<bool>& cancel, bool preserveInnerFace = false,
                                         bool independentEyes = false, std::size_t baseAnchorCount = 0);

}
