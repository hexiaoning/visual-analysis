#pragma once

#include <atomic>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace visual {

struct Candidate {
    std::string model;
    cv::Mat pixels;
    double score{};
    double agreement{};
    double detail{};
    bool moderateConfidence{};
};

using Candidates = std::vector<Candidate>;

Candidate scoreRestoration(const std::string& model, const cv::Mat& restored, const cv::Mat& source);
void rankRestorations(Candidates& candidates);

std::vector<Candidates> restorePortraits(
    const std::vector<cv::Mat>& images,
    const std::filesystem::path& modelDirectory,
    std::optional<cv::Rect> region = std::nullopt,
    bool preferRecall = false);

std::optional<cv::Matx23d> largestPortraitAlignment(const cv::Mat& source,
                                                       const std::filesystem::path& models, bool preferGpu);

struct PortraitMotionResult {
    cv::Mat pixels;
    cv::Matx23d sourceToAligned;
    int contextPixels;
};

struct ScreenPortraitResult {
    cv::Mat pixels;
    cv::Matx23d alignedToGenerator;
};

std::optional<cv::Matx23d> centeredScreenAlignment(const cv::Mat& image, const std::filesystem::path& models);

std::optional<ScreenPortraitResult> restoreMoirePortrait(
    const cv::Mat& source, const cv::Matx23d& sourceToAligned,
    const std::filesystem::path& models, bool preferGpu, const std::atomic<bool>& cancel);

PortraitMotionResult restorePortraitMotion(const cv::Mat& source, const std::filesystem::path& models,
                                           std::optional<cv::Matx23d> sourceToAligned, bool preferGpu);

Candidates restorePlate(const cv::Mat& image, cv::Rect region);
cv::Mat deblurPlate(const cv::Mat& crop, int length, int angle);

class VideoPortraitRestorer {
public:
    explicit VideoPortraitRestorer(const std::filesystem::path& modelDirectory);
    ~VideoPortraitRestorer();
    std::pair<cv::Mat, int> restore(const cv::Mat& pixels);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}
