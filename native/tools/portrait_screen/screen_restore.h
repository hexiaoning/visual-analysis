#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

namespace visual::screen {

struct Peaks {
    std::vector<cv::Point2f> frequencies;
    std::vector<cv::Point2f> periods;
};

Peaks detect(const cv::Mat& nativeBgr);
cv::Mat averagePeriods(const cv::Mat& nativeBgr, const Peaks& peaks);
cv::Mat subtractCoherentCarrier(const cv::Mat& nativeBgr, const Peaks& peaks);

struct FineScreenCorrection {
    cv::Mat image;
    bool usedOpenCl{};
};

FineScreenCorrection retainLowFrequencies(const cv::Mat& alignedRaw, const cv::Mat& periodAverage, bool preferOpenCl = true);

struct ScreenScaleCandidates {
    cv::Mat moderate;
    cv::Mat broad;
    cv::Mat contours;
    bool usedOpenCl{};
};

ScreenScaleCandidates emphasizeLuminanceScales(const cv::Mat& fineCorrection, bool preferOpenCl = true);
cv::Mat veilEyesCandidate(const cv::Mat& fineCorrection);
cv::Mat mergeCameraPortrait(const cv::Mat& corrected, const cv::Mat& restored);

struct Selection {
    bool usePhase{};
    double carrierRatio{};
    double midbandRatio{};
    double baseCoarseError{};
    double phaseCoarseError{};
};

Selection selectBase(const cv::Mat& alignedRaw, const cv::Mat& previous, const cv::Mat& phase,
                     const Peaks& peaks, const cv::Matx23d& nativeToAligned);

struct CaptureReplayScore {
    double error{};
    double relativeDetail{};
    std::array<std::optional<double>, 4> featureErrors{};
};

struct CaptureReplaySelection {
    double blur{};
    std::size_t selected{};
    std::vector<CaptureReplayScore> scores;
    std::optional<double> chromaBandRms;
    bool squareCarrier{};
    bool contourAlternativeUsed{};
};

// The first aligned crop is the current primary. A current pair is preserved.
CaptureReplaySelection rankAtCaptureResolution(const cv::Mat& nativeBgr, const cv::Matx23d& nativeToAligned,
                                               const std::vector<cv::Mat>& alignedCandidates, bool hasCurrentPair,
                                               bool guardCaptureDetail = false,
                                               std::optional<std::size_t> contourAlternative = std::nullopt);

struct CaptureDetailCandidate {
    std::size_t source;
    cv::Mat image;
};

// The replay must describe the same candidates, with the current primary first.
std::vector<CaptureDetailCandidate> balanceCaptureDetail(const cv::Mat& nativeBgr, const cv::Matx23d& nativeToAligned,
                                                        const std::vector<cv::Mat>& alignedCandidates,
                                                        const CaptureReplaySelection& replay);

struct BoundedCaptureDetail {
    cv::Mat image;
    double relativeDetail{};
    double strength{};
};

struct CaptureDetailProjection {
    double originalRatio{};
    std::optional<BoundedCaptureDetail> background;
    std::optional<BoundedCaptureDetail> linear;
};

CaptureDetailProjection projectCaptureDetail(const cv::Mat& anchor, const cv::Mat& candidate);

struct CaptureToneChoice {
    cv::Mat image;
    std::optional<std::size_t> alternative;
    bool adjustedTone{};
};

CaptureToneChoice chooseCaptureTone(const cv::Mat& observed, const cv::Mat& before,
                                    const std::vector<cv::Mat>& alternatives, double minimumDeficit);

struct ScreenVeilCorrection {
    cv::Mat image;
    cv::Vec3f center;
    bool usedOpenCl{};
};

ScreenVeilCorrection correctScreenVeil(const cv::Mat& candidate, double strength, bool neutral, bool preferOpenCl);

struct VeilToneCandidate {
    std::string_view name;
    bool neutral{};
    cv::Mat image;
};

std::array<VeilToneCandidate, 3> screenVeilVariants(const cv::Mat& candidate);

struct VeilRepresentative {
    cv::Mat image;
    std::optional<std::size_t> restoredPart;
    std::string_view tone;
    double replayRatio{};
    double detailRatio{};
    bool usedOpenCl{};
};

VeilRepresentative refineVeilRepresentative(const cv::Mat& native, const cv::Matx23d& nativeToAligned,
                                           const cv::Mat& guide, const cv::Mat& previous, bool preferOpenCl);

}
