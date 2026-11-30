#include "screen_contours.h"
#include "screen_restore.h"

#include <algorithm>
#include <array>
#include <tuple>
#include <utility>

namespace visual::screen {
namespace {

constexpr double initialRegression = .24;
constexpr std::size_t partCount = 4;

std::optional<std::size_t> unstablePart(const CaptureReplayScore& old, const CaptureReplayScore& next) {
    std::optional<std::size_t> part;
    for (std::size_t i = 0; i < partCount; ++i) {
        const auto a = old.featureErrors[i], b = next.featureErrors[i];
        if (!a || !b || *a <= 1.e-8)
            return std::nullopt;
        if (*b > (1. + initialRegression) * *a && *b - *a > .003) {
            if (part)
                return std::nullopt;
            part = i;
        }
    }
    return part;
}

bool supportsReplacement(const CaptureReplayScore& old, const CaptureReplayScore& parent,
                         const CaptureReplayScore& repaired, std::size_t part, double ratio) {
    if (ratio > .84 || repaired.relativeDetail < 1.12 || repaired.relativeDetail > 2.05)
        return false;
    for (std::size_t i = 0; i < partCount; ++i) {
        if (!repaired.featureErrors[i])
            return false;
        const auto base = *old.featureErrors[i];
        const auto actual = *repaired.featureErrors[i];
        if (i == part) {
            const auto previous = *parent.featureErrors[i];
            if (actual > 1.22 * base || previous - actual < .65 * (previous - base))
                return false;
        } else if (actual > .92 * base) {
            return false;
        }
    }
    return true;
}

}

VeilRepresentative refineVeilRepresentative(const cv::Mat& native, const cv::Matx23d& nativeToAligned,
                                           const cv::Mat& guide, const cv::Mat& previous, bool preferOpenCl) {
    bool accelerated = false;
    std::vector<cv::Mat> candidates{previous};
    const auto assumptions = screenVeilVariants(previous);
    for (const auto& tone : assumptions) {
        const auto first = boostObservedPortraitEdges(guide, tone.image, .72, preferOpenCl);
        auto second = boostObservedPortraitEdges(guide, first.image, .60, preferOpenCl);
        accelerated |= first.usedOpenCl || second.usedOpenCl;
        candidates.push_back(std::move(second.image));
    }
    const auto initial = rankAtCaptureResolution(native, nativeToAligned, candidates, true);
    const auto& old = initial.scores[0];
    std::vector<cv::Mat> repaired{previous};
    std::vector<std::pair<std::size_t, std::size_t>> origin;
    for (std::size_t i = 0; i < assumptions.size(); ++i) {
        if (const auto part = unstablePart(old, initial.scores[i+1])) {
            repaired.push_back(retainScreenPartStructure(previous, candidates[i+1], *part));
            origin.emplace_back(i, *part);
        }
    }
    VeilRepresentative unchanged{previous, std::nullopt, {}, 1., 1., accelerated};
    if (origin.size() < 2)
        return unchanged;

    const auto reviewed = rankAtCaptureResolution(native, nativeToAligned, repaired, true);
    std::array<unsigned, partCount> evidence{};
    std::vector<VeilRepresentative> supported;
    for (std::size_t i = 0; i < origin.size(); ++i) {
        const auto [style, part] = origin[i];
        const auto& score = reviewed.scores[i+1];
        const auto ratio = score.error / std::max(old.error, 1.e-8);
        if (supportsReplacement(old, initial.scores[style+1], score, part, ratio)) {
            evidence[part] |= assumptions[style].neutral ? 1u : 2u;
            supported.push_back({repaired[i+1], part, assumptions[style].name, ratio, score.relativeDetail, accelerated});
        }
    }
    double bestRatio = 1.;
    for (const auto& option : supported) {
        if (evidence[*option.restoredPart] == 3u)
            bestRatio = std::min(bestRatio, option.replayRatio);
    }
    auto best = unchanged;
    for (const auto& option : supported) {
        if (evidence[*option.restoredPart] == 3u && option.replayRatio <= 1.07*bestRatio &&
            std::tuple(option.detailRatio, -option.replayRatio) > std::tuple(best.detailRatio, -best.replayRatio)) {
            best = option;
        }
    }
    return best;
}

}
