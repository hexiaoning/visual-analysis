#include "exposure_contrast.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace portrait_moments;

namespace {
void require(bool ok) {
    if (!ok)
        throw std::runtime_error("Contrast invariant failed.");
}

template<typename Fn>
void expectInvalid(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid input rejection.");
}
}

int main() {
    try {
        cv::setNumThreads(1);
        Changes offsets;
        for (auto& field : offsets)
            field = cv::Mat::zeros(192, 192, CV_32F);
        cv::Mat flat(512, 512, CV_8UC3, cv::Scalar(41, 90, 170));
        const auto single = bracketViews(flat, offsets);
        require(single.size() == 1 && cv::norm(single.front(), flat, cv::NORM_INF) == 0.);
        const auto unchanged = middleView(flat, offsets);
        require(cv::norm(unchanged, flat, cv::NORM_INF) == 0.);
        require(cv::norm(fuseContrast(flat, offsets, unchanged), flat, cv::NORM_INF) == 0.);

        // The observed contour must stay put even when the adjacent wall is bright.
        auto step = flat.clone();
        step.colRange(256, 512).setTo(cv::Scalar(141, 190, 240));
        const auto backup = step.clone();
        offsets[0].setTo(-5.f);
        offsets[3].setTo(5.f);
        const auto center = middleView(step, offsets);
        const auto fused = fuseContrast(step, offsets, center);
        require(fused.size() == step.size() && fused.type() == step.type());
        require(cv::norm(backup, step, cv::NORM_INF) == 0.);
        require(cv::norm(fused, step, cv::NORM_INF) > 0.);
        for (int x = 0; x < 512; ++x)
            require((fused.at<cv::Vec3b>(230, x)[1] < 140) == (x < 256));
        // A reversal leaves the midpoint, energy, and fixed middle view unchanged.
        std::reverse(offsets.begin(), offsets.end());
        require(cv::norm(fuseContrast(step, offsets, center), fused, cv::NORM_INF) == 0.);
        expectInvalid([&] { middleView(step.row(0), offsets); });
        expectInvalid([&] { fuseContrast(step, offsets, flat.col(0)); });
        offsets[1].at<float>(77, 77) = std::numeric_limits<float>::quiet_NaN();
        expectInvalid([&] { middleView(step, offsets); });
        expectInvalid([&] { bracketViews(step, offsets); });
        offsets[1] = cv::Mat::zeros(192, 191, CV_32F);
        expectInvalid([&] { fuseContrast(step, offsets, center); });
        std::cout << "Exposure contrast checks passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
