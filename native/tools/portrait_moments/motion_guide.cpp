#include "motion_guide.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace portrait_moments {
namespace {
cv::Mat smooth(const cv::Mat& p, double sigma) {
    cv::Mat out;
    cv::GaussianBlur(p, out, {}, sigma);
    return out;
}

void check(const cv::Mat& p) {
    if (p.size() != cv::Size(512, 512) || p.type() != CV_8UC3)
        throw std::invalid_argument("Expected aligned 512x512 BGR pixels.");
}

// A bright outlier should not determine the exposure of a dark face.
double gainFor(const cv::Mat& p) {
    std::array<int, 256> counts{};
    for (int y = 0; y < p.rows; ++y) {
        const auto* row = p.ptr<unsigned char>(y);
        for (int i = 0; i < p.cols * 3; ++i)
            ++counts[row[i]];
    }
    const double index = .99 * (p.total() * 3 - 1);
    auto valueAt = [&](int rank) {
        for (int i = 0; i < 256; ++i)
            if ((rank -= counts[i]) < 0) return i;
        return 255;
    };
    const auto lower = static_cast<int>(index);
    const double value = std::lerp(double(valueAt(lower)), double(valueAt(lower + 1)), index - lower);
    return std::min(3., 198. / (value + 1.));
}
}

DirectionalInput motionInput(const cv::Mat& portrait, double along) {
    if (along != .18 && along != .30)
        throw std::invalid_argument("Unsupported motion scale.");
    check(portrait);
    cv::Mat y;
    cv::cvtColor(portrait, y, cv::COLOR_BGR2GRAY);
    y.convertTo(y, CV_32F);
    double xx = 0., yy = 0., xy = 0.;
    for (double sigma : {1.5, 2.5, 4.}) {
        const cv::Mat band = smooth(y, sigma) - smooth(y, 4 * sigma);
        const auto region = band(cv::Rect(126, 154, 260, 260));
        double a = 0., b = 0., c = 0.;
        for (int j = 0; j < region.rows; ++j) {
            const int top = std::max(0, j - 1), bottom = std::min(j + 1, region.rows - 1);
            const auto *u = region.ptr<float>(top), *v = region.ptr<float>(bottom);
            const auto* row = region.ptr<float>(j);
            for (int i = 0; i < region.cols; ++i) {
                const int lo = std::max(0, i - 1), hi = std::min(i + 1, region.cols - 1);
                const double dx = (row[hi] - row[lo]) / double(hi - lo);
                const double dy = (v[i] - u[i]) / double(bottom - top);
                a += dx * dx;
                b += dy * dy;
                c += dx * dy;
            }
        }
        if (a + b < 1.e-6) continue;
        xx += a / (a + b);
        yy += b / (a + b);
        xy += c / (a + b);
    }
    const double gap = std::hypot(xx - yy, 2 * xy);
    const double ratio = (xx + yy + gap) / std::max(1.e-6, xx + yy - gap);
    const double angle = gap > 1.e-8 ? .5 * std::atan2(-2 * xy, yy - xx) : 0.;
    const double x = std::cos(angle), v = std::sin(angle);
    constexpr double across = .61;
    const cv::Matx23d transform(along*x, along*v, 128. - along*(256*x + 284*v),
                               -across*v, across*x, 128. - across*(284*x - 256*v));
    cv::Mat p;
    portrait.convertTo(p, CV_32F);
    p = smooth(p, .72);
    cv::Mat average = cv::Mat::zeros(p.size(), p.type());
    // Directional antialiasing before contraction.
    for (double t : {-.34, -.17, 0., .17, .34}) {
        cv::Mat sample;
        cv::warpAffine(p, sample, cv::Matx23d(1., 0., -x*t/along, 0., 1., -v*t/along),
                       p.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        average += sample;
    }
    cv::Mat cut;
    cv::warpAffine(average * .2, cut, transform, {256, 256}, cv::INTER_CUBIC, cv::BORDER_REFLECT_101);
    const double gain = gainFor(portrait);
    cut *= gain;
    cv::max(cut, 0., cut);
    cv::min(cut, 255., cut);
    return {cut, transform, gain, ratio};
}

cv::Mat motionResidual(const cv::Mat& portrait, const DirectionalInput& input, const cv::Mat& prediction) {
    check(portrait);
    if (prediction.type() != CV_32FC3 || prediction.size() != cv::Size(256,256) ||
        !cv::checkRange(prediction, true, nullptr, -65536., 65536.))
        throw std::invalid_argument("Invalid deblurred BGR image.");
    // Map only the network residual back, retaining detail lost in resampling.
    cv::Mat delta, restored;
    cv::warpAffine((prediction - input.pixels) / input.gain, delta, input.transform,
                   portrait.size(), cv::WARP_INVERSE_MAP | cv::INTER_CUBIC, cv::BORDER_REFLECT_101);
    portrait.convertTo(restored, CV_32F);
    restored += delta;
    return restored;
}

cv::Mat motionGuide(const cv::Mat& pixels) {
    if (pixels.size() != cv::Size(512, 512) || pixels.type() != CV_32FC3)
        throw std::invalid_argument("Expected a floating point motion estimate.");
    const cv::Mat& restored = pixels;
    cv::Mat y, detail, output;
    cv::cvtColor(restored, y, cv::COLOR_BGR2GRAY);
    const cv::Mat increment = .58 * (y - smooth(y, 3.)) + .45 * (smooth(y, .8) - smooth(y, 2.2));
    cv::cvtColor(increment, detail, cv::COLOR_GRAY2BGR);
    cv::add(restored, detail, output, cv::noArray(), CV_8U);
    return output;
}
}
