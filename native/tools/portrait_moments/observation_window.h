#pragma once
#include "sharp_views.h"

namespace portrait_moments {
struct ObservationWindow {
    cv::Mat valid; // 255 where no padding has been inferred.
    int uncertain=0;
    int detected=0;
    cv::Mat render(const cv::Mat& image) const;
};
// Only for aligned crops created with reflection padding. The raw RGB
// data stays intact under the alpha channel, even for a false positive.
ObservationWindow observationWindow(const cv::Mat& raw);
// Replace hidden pixels with equal values before comparing the outlines.
bool differentVisibleContours(const cv::Mat& a,const cv::Mat& b,const cv::Mat& valid);
bool refineAsymmetric(const cv::Mat& raw,const ObservationWindow& window,std::vector<SharpView>& views);
void removeReflectedDuplicates(const cv::Mat& raw,const ObservationWindow& window,
                               std::vector<SharpView>& views);
}
