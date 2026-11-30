#pragma once

#include "two_tap_weights.h"
#include <opencv2/core.hpp>
#include <vector>

namespace portrait_selection {

struct TwoTapShift {
    cv::Point offset;
    double spectral_evidence;
};

struct TwoTapSearch {
    std::vector<TwoTapShift> offsets;
    bool used_opencl = false;
    double feasibility_milliseconds = 0.;
};

// Return every exactly replayable integer shift within the search square, in
// descending spectral order. Tap reversals are equivalent and occur once.
TwoTapSearch rank_two_tap_shifts(const cv::Mat& observed, int maximum_shift, TwoTapWeights weights = {});

} // namespace portrait_selection
