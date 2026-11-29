#include "opponent_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <vector>

namespace portrait_selection {
namespace {

constexpr int side = 256;
constexpr std::array<std::array<double, 4>, 4> facial_parts{{
    {.35, .465, .095, .07}, {.65, .465, .095, .07}, {.50, .57, .086, .105}, {.50, .705, .12, .088},
}};

cv::Mat smooth(const cv::Mat& values, double sigma) {
    cv::Mat result;
    cv::GaussianBlur(values, result, {}, sigma, 0., cv::BORDER_REFLECT_101);
    return result;
}

cv::Mat opponent_channels(const cv::Mat& portrait) {
    if (portrait.size() != cv::Size(512, 512) || portrait.type() != CV_8UC3)
        throw std::invalid_argument("Expected a 512x512 BGR geometry control");
    cv::Mat floats, small, result;
    portrait.convertTo(floats, CV_32F, 1. / 255.);
    cv::resize(floats, small, {side, side}, 0., 0., cv::INTER_AREA);
    cv::transform(small, result, cv::Matx33f(.114f, .587f, .299f, 0.f, -1.f, 1.f, 1.f, -1.f, 0.f));
    return result;
}

cv::Mat pose_mask() {
    cv::Mat mask = cv::Mat::zeros(side, side, CV_8U);
    for (int y = 63; y < 224; ++y) {
        for (int x = 11; x < 245; ++x) {
            const double distance = std::hypot((x - 128.) / 110., (y - 143.) / 115.);
            if (distance > .78 && distance < 1.09)
                mask.at<unsigned char>(y, x) = 255;
        }
    }
    return mask;
}

cv::Mat align_pose(const cv::Mat& first, const cv::Mat& second) {
    const auto gradient = [](const cv::Mat& values) {
        cv::Mat luminance;
        cv::extractChannel(values, luminance, 0);
        const cv::Mat filtered = smooth(luminance, 1.) - smooth(luminance, 3.75);
        return filtered;
    };
    const static cv::Mat mask = pose_mask();
    cv::Mat transform = cv::Mat::eye(2, 3, CV_32F);
    double correlation = 0.;
    try {
        correlation = cv::findTransformECC(gradient(first), gradient(second), transform, cv::MOTION_EUCLIDEAN,
            {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 28, .000001}, mask, 3);
    } catch (const cv::Exception& error) {
        if (error.code != cv::Error::StsNoConv)
            throw;
        return {};
    }
    constexpr double center = (side - 1) * .5;
    const auto* x = transform.ptr<float>(0);
    const auto* y = transform.ptr<float>(1);
    const double distance = std::hypot((x[0] + x[1] - 1.) * center + x[2],
                                       (y[0] + y[1] - 1.) * center + y[2]);
    const double angle = std::abs(std::atan2(y[0], x[0])) * 180. / std::numbers::pi;
    if (!std::isfinite(correlation) || correlation < .82 || distance > 3.2 || angle > 1.55)
        return {};
    cv::Mat aligned;
    cv::warpAffine(second, aligned, transform, {side, side}, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                   cv::BORDER_REFLECT_101);
    return aligned;
}

std::vector<cv::Point2f> offsets() {
    std::vector<cv::Point2f> result{{0.f, 0.f}};
    for (double radius : {.5, 1., 1.5, 2., 3., 4., 5.}) {
        for (int n = 0; n < 16; ++n) {
            const double angle = n * (std::numbers::pi / 8.);
            result.emplace_back(static_cast<float>(radius * std::cos(angle)),
                                static_cast<float>(radius * std::sin(angle)));
        }
    }
    return result;
}

struct LocalSample {
    cv::Point location;
    int fold;
};

struct BandFit {
    cv::Vec3d error{};
    cv::Vec3d power{};
};

std::array<BandFit, 2> fit_bands(const cv::Mat& first, const cv::Mat& second,
                                const std::vector<LocalSample>& pixels, const std::array<int, 2>& counts) {
    std::array<cv::Vec3d, 2> aa{}, ab{}, bb{};
    for (const auto& pixel : pixels) {
        const cv::Vec3d a(first.at<cv::Vec3f>(pixel.location));
        const cv::Vec3d b(second.at<cv::Vec3f>(pixel.location));
        aa[pixel.fold] += a.mul(a);
        ab[pixel.fold] += a.mul(b);
        bb[pixel.fold] += b.mul(b);
    }
    std::array<BandFit, 2> result{};
    for (int fold = 0; fold < 2; ++fold) {
        const double count = counts[fold];
        for (int channel = 0; channel < 3; ++channel) {
            const double a = aa[fold][channel], cross = ab[fold][channel], b = bb[fold][channel];
            const double gain = std::clamp(cross / std::max(b, 1.e-10), .72, 1.38);
            result[fold].power[channel] = (a + b) / (2. * count);
            result[fold].error[channel] = (a - 2. * gain * cross + gain * gain * b) / count;
        }
    }
    return result;
}

double local_displacement(const cv::Mat& first, const cv::Mat& second, const std::array<double, 4>& region) {
    const double cx = region[0] * side, cy = region[1] * side;
    const double rx = region[2] * side, ry = region[3] * side;
    const cv::Rect patch(static_cast<int>(std::floor(cx - rx)), static_cast<int>(std::floor(cy - ry)),
                         static_cast<int>(std::ceil(cx + rx) - std::floor(cx - rx)),
                         static_cast<int>(std::ceil(cy + ry) - std::floor(cy - ry)));
    cv::Mat base(patch.size(), CV_32FC2), taper(patch.size(), CV_32F);
    std::vector<LocalSample> pixels;
    std::array<int, 2> counts{};
    for (int y = 0; y < patch.height; ++y) {
        for (int x = 0; x < patch.width; ++x) {
            const int gx = x + patch.x, gy = y + patch.y;
            const double u = (gx - cx) / (rx * .66), v = (gy - cy) / (ry * .74);
            base.at<cv::Vec2f>(y, x) = {static_cast<float>(gx), static_cast<float>(gy)};
            taper.at<float>(y, x) = static_cast<float>(std::exp(-.5 * (u * u + v * v)));
            const double nx = (gx + .5 - cx) / rx, ny = (gy + .5 - cy) / ry;
            if (nx * nx + ny * ny <= 1.) {
                // Select a displacement on one set of blocks and verify it on the other.
                const int fold = (gx / 4 + gy / 4) % 2;
                ++counts[fold];
                pixels.push_back({{x, y}, fold});
            }
        }
    }
    const static auto shifts = offsets();
    cv::Mat map_first(patch.size(), CV_32FC2), map_second(patch.size(), CV_32FC2), a, b;
    std::vector<std::array<BandFit, 2>> fits;
    fits.reserve(shifts.size());
    for (const auto shift : shifts) {
        const cv::Vec2f half_shift(.5f * shift.x, .5f * shift.y);
        for (int y = 0; y < patch.height; ++y) {
            const auto* row = base.ptr<cv::Vec2f>(y);
            const auto* weight = taper.ptr<float>(y);
            auto* l = map_first.ptr<cv::Vec2f>(y);
            auto* r = map_second.ptr<cv::Vec2f>(y);
            for (int x = 0; x < patch.width; ++x) {
                const auto move = half_shift * weight[x];
                l[x] = row[x] - move;
                r[x] = row[x] + move;
            }
        }
        cv::remap(first, a, map_first, {}, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        cv::remap(second, b, map_second, {}, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        fits.push_back(fit_bands(a, b, pixels, counts));
    }
    const auto& baseline = fits.front();
    std::array<std::size_t, 2> chosen{};
    std::array<double, 2> supported{};
    for (int fold = 0; fold < 2; ++fold) {
        double cost = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < fits.size(); ++i) {
            const double value = fits[i][fold].error[0] / std::max(baseline[fold].power[0], 1.e-7) +
                                 .001 * shifts[i].dot(shifts[i]);
            if (value < cost) {
                cost = value;
                chosen[fold] = i;
            }
        }
        const int held = 1 - fold;
        const auto gain = baseline[held].error - fits[chosen[fold]][held].error;
        const auto& power = baseline[held].power;
        const double luminance = std::sqrt(std::max(0., gain[0])) / std::max(.005, std::sqrt(power[0]));
        const double chroma = std::sqrt(std::max(0., gain[1] + gain[2]));
        const double color = chroma / std::max(.0045, std::sqrt(power[1] + power[2]));
        supported[fold] = std::min(luminance, color) * std::min(1., chroma / .0035);
    }
    const auto a_shift = shifts[chosen[0]], b_shift = shifts[chosen[1]];
    const double agreement = std::max(0., a_shift.ddot(b_shift) /
        std::max(1.e-10, cv::norm(a_shift) * cv::norm(b_shift)));
    return std::min(supported[0], supported[1]) * agreement;
}

double directed_displacement(const cv::Mat& first, const cv::Mat& second) {
    const auto aligned = align_pose(first, second);
    if (aligned.empty())
        return 0.;
    const cv::Mat a = smooth(first, .85) - smooth(first, 3.4);
    const cv::Mat b = smooth(aligned, .85) - smooth(aligned, 3.4);
    double strongest = 0.;
    for (const auto& region : facial_parts)
        strongest = std::max(strongest, local_displacement(a, b, region));
    return strongest;
}

} // namespace

double measure_color_displacement(const cv::Mat& first, const cv::Mat& second) {
    const auto a = opponent_channels(first), b = opponent_channels(second);
    return std::min(directed_displacement(a, b), directed_displacement(b, a));
}

} // namespace portrait_selection
