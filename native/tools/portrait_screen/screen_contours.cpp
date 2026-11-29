#include "screen_contours.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace visual::screen {
namespace {

constexpr int side = 192;
constexpr int cropSize = 512;
using Bands = std::array<cv::Mat, 2>;
using Coefficients = cv::Vec<double, 7>;
using Folds = std::array<std::vector<int>, 2>;

cv::Mat blur(const cv::Mat& input, double sigma) {
    cv::Mat result;
    cv::GaussianBlur(input, result, {}, sigma, sigma, cv::BORDER_REFLECT_101);
    return result;
}

cv::Mat luminance(const cv::Mat& image) {
    cv::Mat floating, result;
    image.convertTo(floating, CV_32F);
    cv::cvtColor(floating, result, cv::COLOR_BGR2GRAY);
    return result;
}

cv::Mat thumbnail(const cv::Mat& image) {
    cv::Mat gray, small, result;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, small, {side, side}, 0., 0., cv::INTER_AREA);
    small.convertTo(result, CV_32F, 1. / 255.);
    return result;
}

cv::Mat shifted(const cv::Mat& image, double x, double y) {
    cv::Mat result;
    cv::warpAffine(image, result, cv::Matx23d(1., 0., x, 0., 1., y), image.size(), cv::INTER_LINEAR,
                   cv::BORDER_REFLECT_101);
    return result;
}

cv::Mat addLuminance(const cv::Mat& image, const cv::Mat& delta, float limit) {
    cv::Mat output(image.size(), image.type());
    for (int y = 0; y < image.rows; ++y) {
        const auto* input = image.ptr<cv::Vec3b>(y);
        const auto* correction = delta.ptr<float>(y);
        auto* result = output.ptr<cv::Vec3b>(y);
        for (int x = 0; x < image.cols; ++x) {
            const float u = (x - 254.f) / 169.f, v = (y - 306.f) / 169.f;
            const float alpha = std::clamp((1.33f - std::sqrt(u * u + v * v)) / .33f, 0.f, 1.f);
            const float change = alpha * std::clamp(correction[x], -limit, limit);
            for (int c = 0; c < 3; ++c)
                result[x][c] = cv::saturate_cast<unsigned char>(input[x][c] + change);
        }
    }
    return output;
}

cv::Mat guideDetail(const cv::Mat& observed, const cv::Mat& guide, const cv::Mat& donor) {
    if (cv::norm(guide, donor, cv::NORM_INF) == 0.)
        return guide.clone();
    const cv::Mat raw = luminance(observed), reference = luminance(guide);
    const cv::Mat difference = luminance(donor) - reference;
    const cv::Mat r = blur(raw, 1.3) - blur(raw, 3.7);
    const cv::Mat g = blur(reference, 1.3) - blur(reference, 3.7);
    const cv::Mat cross = blur(r.mul(g), 6.), rawEnergy = blur(r.mul(r), 6.), guideEnergy = blur(g.mul(g), 6.);
    const cv::Mat middle = blur(difference, 1.05), wide = blur(difference, 5.);
    cv::Mat delta(guide.size(), CV_32F);
    for (std::size_t i = 0; i < guide.total(); ++i) {
        const float a = std::max(0.f, rawEnergy.ptr<float>()[i]);
        const float b = std::max(0.f, guideEnergy.ptr<float>()[i]);
        const float strength = std::clamp(cross.ptr<float>()[i] / std::sqrt(.22f + a*b), 0.f, 1.f)
            * std::sqrt(a) / (1.8f + std::sqrt(a));
        const float m = middle.ptr<float>()[i], w = wide.ptr<float>()[i];
        delta.ptr<float>()[i] = .84f * (difference.ptr<float>()[i] - m) + (.82f - .57f * strength) * (m - w) + .21f * w;
    }
    return addLuminance(guide, delta, 45.f);
}

struct ReplayGrid {
    std::array<std::array<double, 6>, side * side> ambient{};
    Folds surround;

    ReplayGrid() {
        constexpr std::array<std::array<float, 4>, 4> parts{{
            {.35f, .47f, .094f, .074f}, {.65f, .47f, .094f, .074f},
            {.50f, .58f, .089f, .105f}, {.50f, .71f, .126f, .100f},
        }};
        for (int i = 0; i < side * side; ++i) {
            const int x = i % side, y = i / side;
            const float u = (x + .5f) / side, v = (y + .5f) / side;
            const float dx = u - .5f, dy = v - .5f;
            ambient[i] = {1., dx, dy, dx * dy, dx * dx, dy * dy};
            const auto within = [&](const auto& shape) {
                const float a = (u - shape[0]) / shape[2], b = (v - shape[1]) / shape[3];
                return a*a + b*b < 1.f;
            };
            if (within(std::array{.5f, .57f, .39f, .41f}) && std::none_of(parts.begin(), parts.end(), within)) {
                surround[(y / 7 + x / 8) % 2].push_back(i);
            }
        }
    }
};

const ReplayGrid& grid() {
    static const ReplayGrid value;
    return value;
}

Folds fittingPixels(const cv::Mat& observed) {
    Folds usable;
    for (int fold = 0; fold < 2; ++fold) {
        for (const int i : grid().surround[fold]) {
            const float p = observed.ptr<float>()[i];
            if (p > .027f && p < .983f)
                usable[fold].push_back(i);
        }
    }
    return usable;
}

Coefficients fitExposure(const cv::Mat& signal, const cv::Mat& observed, const std::vector<int>& points) {
    constexpr std::array damping{.04, .006, .55, .55, 1.8, 2.5, 2.5};
    constexpr std::array lower{.55, -.34, -.7, -.7, -.75, -.88, -.88};
    constexpr std::array upper{1.75, .34, .7, .7, .75, .88, .88};
    cv::Matx<double, 7, 7> normal = cv::Matx<double, 7, 7>::zeros();
    Coefficients target = Coefficients::all(0.);
    for (const int i : points) {
        Coefficients basis;
        basis[0] = signal.ptr<float>()[i];
        std::copy(grid().ambient[i].begin(), grid().ambient[i].end(), basis.val + 1);
        const float response = observed.ptr<float>()[i];
        for (int a = 0; a < 7; ++a) {
            target[a] += basis[a] * response;
            for (int b = 0; b <= a; ++b)
                normal(a, b) += basis[a] * basis[b];
        }
    }
    for (int a = 0; a < 7; ++a) {
        normal(a, a) += damping[a];
        for (int b = 0; b < a; ++b)
            normal(b, a) = normal(a, b);
    }
    auto result = normal.solve(target, cv::DECOMP_CHOLESKY);
    for (int a = 0; a < 7; ++a)
        result[a] = std::clamp(result[a], lower[a], upper[a]);
    return result;
}

float replayPixel(float input, int i, const Coefficients& values) {
    double result = values[0] * input;
    for (int a = 0; a < 6; ++a)
        result += values[a + 1] * grid().ambient[i][a];
    return static_cast<float>(result);
}

Bands signedBands(const cv::Mat& plane) {
    const cv::Mat fine = blur(plane, .70), mid = blur(plane, 1.65), wide = blur(plane, 3.2);
    return {fine - mid, mid - wide};
}

std::array<ContourCamera, 2> findCameras(const cv::Mat& observed, const cv::Mat& guide, const Folds& folds) {
    const Bands observedBands = signedBands(observed);
    std::array<ContourCamera, 2> choices{};
    std::array best{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    for (const double sigma : {.45, 1.34, 2.46}) {
        const cv::Mat blurred = blur(guide, sigma);
        for (const double x : {-1.65, 0., 1.65}) {
            for (const double y : {-1.65, 0., 1.65}) {
                const auto frame = shifted(blurred, x, y);
                const Bands bands = signedBands(frame);
                for (int fold = 0; fold < 2; ++fold) {
                    const auto& points = folds[fold];
                    const auto values = fitExposure(frame, observed, points);
                    double tone = 0.;
                    std::array<double, 2> error{}, energy{};
                    for (const int i : points) {
                        tone += std::abs(replayPixel(frame.ptr<float>()[i], i, values) - observed.ptr<float>()[i]);
                        for (int b = 0; b < 2; ++b) {
                            const double target = observedBands[b].ptr<float>()[i];
                            const double delta = values[0] * bands[b].ptr<float>()[i] - target;
                            error[b] += delta * delta;
                            energy[b] += target * target;
                        }
                    }
                    const double count = static_cast<double>(points.size());
                    double objective = 2.2 * tone / count + .007 * (x*x + y*y);
                    for (int b = 0; b < 2; ++b)
                        objective += .5 * (error[b] + count * 5.e-6) / (energy[b] + count * 6.e-5);
                    if (objective < best[fold]) {
                        best[fold] = objective;
                        choices[fold] = {sigma, x, y};
                    }
                }
            }
        }
    }
    return choices;
}

cv::Mat pullBack(const cv::Mat& image, const cv::Mat& observed, ContourCamera camera, const std::vector<int>& points) {
    const cv::Mat projected = shifted(blur(image, camera.sigma), camera.x, camera.y);
    const auto values = fitExposure(projected, observed, points);
    cv::Mat residual(observed.size(), CV_32F);
    for (std::size_t i = 0; i < observed.total(); ++i) {
        residual.ptr<float>()[i] = observed.ptr<float>()[i] -
            replayPixel(projected.ptr<float>()[i], static_cast<int>(i), values);
    }
    const cv::Mat broad = blur(residual, 2.7);
    const cv::Mat delta = 1.6 * (blur(residual, .55) - broad) + .24 * broad;
    return blur(shifted(delta, -camera.x, -camera.y), std::max(.43, .72 * camera.sigma)) / values[0];
}

} // namespace

ScreenContourProjection projectScreenContours(const cv::Mat& observed, const cv::Mat& guide, const cv::Mat& donor,
                                              bool retainIntermediate) {
    for (const auto& image : {observed, guide, donor}) {
        if (image.size() != cv::Size(cropSize, cropSize) || image.type() != CV_8UC3)
            throw std::invalid_argument("Screen contour projection requires three aligned 512 by 512 BGR images");
    }
    ScreenContourProjection result;
    result.guided = guideDetail(observed, guide, donor);
    result.projected = result.guided;
    const cv::Mat target = thumbnail(observed);
    const Folds folds = fittingPixels(target);
    if (std::any_of(folds.begin(), folds.end(), [](const auto& v) { return v.size() < 280; }))
        return result;
    result.cameras = findCameras(target, thumbnail(result.guided), folds);
    for (int iteration = 0; iteration < 3; ++iteration) {
        const auto current = thumbnail(result.projected);
        const auto a = pullBack(current, target, (*result.cameras)[0], folds[0]);
        const auto b = pullBack(current, target, (*result.cameras)[1], folds[1]);
        cv::Mat common(target.size(), CV_32F);
        for (std::size_t i = 0; i < common.total(); ++i) {
            const float p = a.ptr<float>()[i], q = b.ptr<float>()[i];
            common.ptr<float>()[i] = p*q > 0.f ? std::copysign(std::min(std::abs(p), std::abs(q)), p) : 0.f;
        }
        cv::Mat enlarged;
        cv::resize(common, enlarged, guide.size(), 0., 0., cv::INTER_CUBIC);
        result.projected = addLuminance(result.projected, enlarged * 255.f, 11.f);
        if (retainIntermediate && iteration < static_cast<int>(result.intermediate.size())) {
            result.intermediate[iteration] = result.projected;
        }
    }
    return result;
}

}
