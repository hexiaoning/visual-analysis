#pragma once

#include <array>
#include <cstddef>

#include <opencv2/core.hpp>

namespace portrait_selection {

inline constexpr std::size_t source_evidence_dimensions = 72;

struct SourceEvidenceModel {
    std::array<double, source_evidence_dimensions> scale;
    std::array<double, source_evidence_dimensions> coefficients;
};

// Scores four ordered, aligned 512x512 BGR proposals from one observation.
// The prior images are the corresponding four proposals before refinement.
// Larger scores rank first within this group.
std::array<double, 4> rank_source_evidence(const cv::Mat& source,
    const std::array<cv::Mat, 4>& proposals, const std::array<cv::Mat, 4>& prior,
    const SourceEvidenceModel& model);

}
