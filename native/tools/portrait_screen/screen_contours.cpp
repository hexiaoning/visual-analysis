#include "screen_contours.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <opencv2/core/ocl.hpp>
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

// The halo includes the radius of the broadest float Gaussian at sigma 6.8.
const cv::Rect evidenceCrop(127, 189, 259, 238);
constexpr std::array<std::array<int, 4>, 4> portraitPartGeometry{{
    {192, 240, 38, 24}, {320, 240, 38, 24}, {257, 310, 34, 35}, {256, 373, 51, 26},
}};

Bands evidenceBands(const cv::Mat& image) {
    if (image.type() != CV_8UC3 || image.size() != cv::Size(cropSize, cropSize))
        throw std::invalid_argument("Contour evidence requires aligned 512 by 512 BGR images");
    const auto plane = luminance(image(evidenceCrop));
    const auto mid = blur(plane, 3.1);
    return {blur(plane, 1.42) - mid, mid - blur(plane, 6.8)};
}

struct EvidenceRegion {
    cv::Rect area;
    cv::Mat weights;
};

const std::array<EvidenceRegion, 4>& evidenceRegions() {
    static const auto result = [] {
        std::array<EvidenceRegion, 4> regions;
        for (std::size_t i = 0; i < regions.size(); ++i) {
            const auto [x, y, rx, ry] = portraitPartGeometry[i];
            auto& item = regions[i];
            item.area = {x - rx - evidenceCrop.x, y - ry - evidenceCrop.y, 2*rx + 1, 2*ry + 1};
            item.weights.create(item.area.size(), CV_32F);
            for (int row = 0; row < item.area.height; ++row) {
                for (int col = 0; col < item.area.width; ++col) {
                    const float dx = static_cast<float>(col - rx) / rx;
                    const float dy = static_cast<float>(row - ry) / ry;
                    item.weights.at<float>(row, col) = std::max(0.f, 1.f - dx*dx - dy*dy);
                }
            }
        }
        return regions;
    }();
    return result;
}

template<class Raster>
Raster gaussian(const Raster& source, double sigma) {
    Raster filtered;
    cv::GaussianBlur(source, filtered, {}, sigma, sigma, cv::BORDER_REFLECT_101);
    return filtered;
}

template<class Raster>
std::array<Raster, 4> contourBands(const cv::Mat& image) {
    constexpr std::array scales{.55, 1.35, 2.8, 5.5, 11.2};
    Raster gray;
    luminance(image).copyTo(gray);
    auto finer = gaussian(gray, scales.front());
    std::array<Raster, 4> bands;
    for (std::size_t band = 0; band < bands.size(); ++band) {
        auto coarser = gaussian(gray, scales[band + 1]);
        cv::subtract(finer, coarser, bands[band]);
        finer = std::move(coarser);
    }
    return bands;
}

template<class Raster>
Raster localAmplitude(const Raster& band, double sigma) {
    Raster squared;
    cv::multiply(band, band, squared);
    auto energy = gaussian(squared, sigma);
    cv::max(energy, 1.e-5f, energy);
    cv::sqrt(energy, energy);
    return energy;
}

void accumulateBand(cv::Mat& correction, const cv::Mat& input, const cv::Mat& proposal,
                    const cv::Mat& cross, const cv::Mat& support, float mix, float limit) {
    for (int y = 0; y < correction.rows; ++y) {
        auto* result = correction.ptr<float>(y);
        const auto* a = input.ptr<float>(y);
        const auto* b = proposal.ptr<float>(y);
        const auto* c = cross.ptr<float>(y);
        const auto* confidence = support.ptr<float>(y);
        for (int x = 0; x < correction.cols; ++x) {
            const float agreement = std::clamp(c[x] / (.75f + confidence[x]), 0.f, 1.f);
            const float weight = mix * (.22f + .75f * agreement);
            result[x] += std::clamp((b[x] - a[x]) * weight, -limit, limit);
        }
    }
}

void accumulateBand(cv::UMat& correction, const cv::UMat& input, const cv::UMat& proposal,
                    const cv::UMat& cross, const cv::UMat& support, float mix, float limit) {
    static const cv::ocl::ProgramSource program("portrait", "coherent_contours", R"CLC(
        __kernel void accumulate(
            __global float* result, int rp, __global const float* input, int ip,
            __global const float* proposal, int pp, __global const float* cross, int cp,
            __global const float* support, int sp, int w, int h, float mix, float limit) {
            const int x = get_global_id(0), y = get_global_id(1);
            if (x >= w || y >= h)
                return;
            const float agreement = clamp(cross[y*cp+x] / (.75f + support[y*sp+x]), 0.f, 1.f);
            const float weight = mix * (.22f + .75f * agreement);
            result[y*rp+x] += clamp((proposal[y*pp+x] - input[y*ip+x]) * weight, -limit, limit);
        }
    )CLC", "");
    cv::ocl::Kernel kernel("accumulate", program);
    const auto stride = [](const cv::UMat& x) { return static_cast<int>(x.step / sizeof(float)); };
    using Arg = cv::ocl::KernelArg;
    std::size_t range[]{static_cast<std::size_t>(correction.cols), static_cast<std::size_t>(correction.rows)};
    if (kernel.empty() ||
        !kernel.args(Arg::PtrReadWrite(correction), stride(correction), Arg::PtrReadOnly(input), stride(input),
                     Arg::PtrReadOnly(proposal), stride(proposal), Arg::PtrReadOnly(cross), stride(cross),
                     Arg::PtrReadOnly(support), stride(support), correction.cols, correction.rows, mix, limit)
               .run(2, range, nullptr, false)) {
        CV_Error(cv::Error::StsError, "OpenCL contour accumulation failed");
    }
}

template<class Raster>
cv::Mat coherentBandCorrection(const cv::Mat& anchor, const cv::Mat& observed, const cv::Mat& donor) {
    const auto base = contourBands<Raster>(anchor), prior = contourBands<Raster>(donor);
    const auto source = cv::norm(anchor, observed, cv::NORM_INF) == 0. ? base : contourBands<Raster>(observed);
    Raster correction(anchor.size(), CV_32F);
    correction.setTo(0.);
    for (std::size_t band = 0; band < base.size(); ++band) {
        auto baseAmplitude = localAmplitude(base[band], 11.), priorAmplitude = localAmplitude(prior[band], 11.);
        cv::add(baseAmplitude, 1.8f, baseAmplitude);
        cv::add(priorAmplitude, 1.35f, priorAmplitude);
        Raster gain, target, cross, support;
        cv::divide(baseAmplitude, priorAmplitude, gain);
        cv::max(gain, .58f, gain);
        cv::min(gain, 1.4f, gain);
        cv::multiply(prior[band], gain, target);
        cv::multiply(target, source[band], cross);
        cross = gaussian(cross, 6.);
        cv::multiply(localAmplitude(target, 6.), localAmplitude(source[band], 6.), support);
        const auto mix = .57f + .09f * static_cast<float>(band);
        const auto limit = 7.f + 2.f * static_cast<float>(band);
        accumulateBand(correction, base[band], target, cross, support, mix, limit);
    }
    cv::Mat result;
    correction.copyTo(result);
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

CoherentContourTransfer transferCoherentContours(const cv::Mat& anchor, const cv::Mat& observed, const cv::Mat& donor) {
    for (const auto* image : {&anchor, &observed, &donor}) {
        if (image->size() != cv::Size(cropSize, cropSize) || image->type() != CV_8UC3)
            throw std::invalid_argument("Coherent contour transfer requires three aligned 512 by 512 BGR images");
    }
    if (cv::norm(anchor, donor, cv::NORM_INF) == 0.)
        return {anchor.clone(), false};
    cv::Mat correction;
    if (cv::ocl::useOpenCL() && (cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU)) {
        try {
            correction = coherentBandCorrection<cv::UMat>(anchor, observed, donor);
        } catch (const cv::Exception&) {
            correction.release();
        }
    }
    const bool usedOpenCl = !correction.empty();
    if (!usedOpenCl)
        correction = coherentBandCorrection<cv::Mat>(anchor, observed, donor);
    auto result = anchor.clone();
    for (int y = 0; y < result.rows; ++y) {
        auto* pixels = result.ptr<cv::Vec3b>(y);
        const auto* detail = correction.ptr<float>(y);
        const float dy = (y - 286.f) / 187.f;
        for (int x = 0; x < result.cols; ++x) {
            const float dx = (x - 253.f) / 177.f;
            const float alpha = std::clamp((1.15f - std::sqrt(dx*dx + dy*dy)) / .31f, 0.f, 1.f);
            const float addition = alpha * std::clamp(detail[x], -38.f, 38.f);
            for (int c = 0; c < 3; ++c)
                pixels[x][c] = cv::saturate_cast<unsigned char>(pixels[x][c] + addition);
        }
    }
    return {std::move(result), usedOpenCl};
}

std::vector<ScreenContourEvidence> scoreScreenContours(const cv::Mat& guide, const std::vector<cv::Mat>& candidates) {
    if (candidates.empty())
        throw std::invalid_argument("Contour evidence requires at least one candidate");
    const auto observed = evidenceBands(guide);
    const auto& regions = evidenceRegions();
    std::array<Bands, 4> weighted;
    std::array<std::array<double, 2>, 4> observedEnergy;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        for (std::size_t band = 0; band < observed.size(); ++band) {
            const auto part = observed[band](regions[i].area);
            weighted[i][band] = part.mul(regions[i].weights);
            observedEnergy[i][band] = part.dot(weighted[i][band]);
        }
    }
    std::vector<ScreenContourEvidence> output;
    output.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        const auto signal = evidenceBands(candidate);
        ScreenContourEvidence evidence{};
        for (std::size_t i = 0; i < regions.size(); ++i) {
            for (std::size_t band = 0; band < signal.size(); ++band) {
                const auto part = signal[band](regions[i].area);
                const double energy = part.dot(part.mul(regions[i].weights));
                const double denominator = std::sqrt(std::max(2.5, energy * observedEnergy[i][band]));
                const auto correlation = std::clamp(part.dot(weighted[i][band]) / denominator, -1., 1.);
                evidence.parts[i] += correlation / static_cast<double>(signal.size());
            }
        }
        evidence.weakest = *std::min_element(evidence.parts.begin(), evidence.parts.end());
        output.push_back(evidence);
    }
    return output;
}

namespace {

// The ellipse has a 25-pixel halo for the successive Gaussians at 3.1 and 2.8.
const cv::Rect boostCrop(27, 69, 453, 413);

cv::Mat edgeDelta(const cv::Mat& proposed, const cv::Mat& cross, const cv::Mat& candidatePower,
                  const cv::Mat& observedPower) {
    cv::Mat scale, support, delta;
    cv::multiply(candidatePower, observedPower, scale);
    cv::max(scale, .10, scale);
    cv::sqrt(scale, scale);
    cv::divide(cross, scale, support);
    cv::max(support, 0., support);
    cv::min(support, 1., support);
    cv::max(proposed, -9., delta);
    cv::min(delta, 9., delta);
    cv::multiply(delta, support, delta);
    return delta;
}

cv::UMat edgeDelta(const cv::UMat& proposed, const cv::UMat& cross, const cv::UMat& candidatePower,
                   const cv::UMat& observedPower) {
    static const cv::ocl::ProgramSource source("portrait", "observed_edge_boost", R"CLC(
        __kernel void observed_edge_boost(__global float* output, int os,
            __global const float* proposed, int ps, __global const float* cross, int cs,
            __global const float* candidate_power, int cps, __global const float* observed_power, int ops,
            int width, int height) {
            const int x = get_global_id(0), y = get_global_id(1);
            if (x >= width || y >= height)
                return;
            const float scale = sqrt(fmax(.10f, candidate_power[y*cps+x] * observed_power[y*ops+x]));
            const float support = clamp(cross[y*cs+x] / scale, 0.f, 1.f);
            output[y*os+x] = clamp(proposed[y*ps+x], -9.f, 9.f) * support;
        }
    )CLC", "");
    cv::ocl::Kernel kernel("observed_edge_boost", source);
    cv::UMat result(proposed.size(), CV_32F);
    const auto stride = [](const cv::UMat& mat) { return static_cast<int>(mat.step / sizeof(float)); };
    using Arg = cv::ocl::KernelArg;
    std::size_t range[]{static_cast<std::size_t>(result.cols), static_cast<std::size_t>(result.rows)};
    if (kernel.empty() ||
        !kernel.args(Arg::PtrWriteOnly(result), stride(result), Arg::PtrReadOnly(proposed), stride(proposed),
                     Arg::PtrReadOnly(cross), stride(cross), Arg::PtrReadOnly(candidatePower), stride(candidatePower),
                     Arg::PtrReadOnly(observedPower), stride(observedPower), result.cols, result.rows)
               .run(2, range, nullptr, true)) {
        CV_Error(cv::Error::StsError, "OpenCL observed edge boost failed");
    }
    return result;
}

template<class Raster>
cv::Mat observedEdgeDelta(const cv::Mat& guide, const cv::Mat& candidate) {
    const auto band = [](const cv::Mat& image) {
        Raster plane;
        luminance(image(boostCrop)).copyTo(plane);
        Raster result;
        cv::subtract(gaussian(plane, 1.42), gaussian(plane, 3.1), result);
        return result;
    };
    const auto observed = band(guide), proposed = band(candidate);
    Raster cross, candidatePower, observedPower;
    cv::multiply(proposed, observed, cross);
    cv::multiply(proposed, proposed, candidatePower);
    cv::multiply(observed, observed, observedPower);
    cv::Mat result;
    edgeDelta(proposed, gaussian(cross, 2.8), gaussian(candidatePower, 2.8), gaussian(observedPower, 2.8)).copyTo(result);
    return result;
}

cv::Mat boostPartWeights(unsigned mask) {
    cv::Mat weights = cv::Mat::zeros(boostCrop.size(), CV_32F);
    for (std::size_t i = 0; i < portraitPartGeometry.size(); ++i) {
        if ((mask & (1u << i)) == 0)
            continue;
        const auto [x, y, rx, ry] = portraitPartGeometry[i];
        const int width = static_cast<int>(std::ceil(1.2 * rx));
        const int height = static_cast<int>(std::ceil(1.22 * ry));
        for (int row = y - height; row <= y + height; ++row) {
            auto* line = weights.ptr<float>(row - boostCrop.y);
            const float dy = ((row - y) / static_cast<float>(ry)) / 1.22f;
            for (int col = x - width; col <= x + width; ++col) {
                const float dx = ((col - x) / static_cast<float>(rx)) / 1.20f;
                const float support = std::max(0.f, 1.f - dx*dx - dy*dy);
                auto& total = line[col - boostCrop.x];
                total = std::min(1.f, total + support*support*(3.f - 2.f*support));
            }
        }
    }
    return weights;
}

}

CoherentContourTransfer boostObservedPortraitEdges(const cv::Mat& guide, const cv::Mat& candidate,
                                                    double strength, bool preferOpenCl, std::optional<unsigned> partMask) {
    if (guide.type() != CV_8UC3 || guide.size() != cv::Size(cropSize, cropSize) ||
        candidate.type() != guide.type() || candidate.size() != guide.size())
        throw std::invalid_argument("Observed edge boost requires aligned 512 by 512 BGR images");
    if (!std::isfinite(strength) || strength < 0. || strength > .72)
        throw std::invalid_argument("Observed edge boost strength must be in [0, 0.72]");
    if (partMask && *partMask > 15)
        throw std::invalid_argument("Observed edge boost part mask must be in [0, 15]");
    cv::Mat result = candidate.clone();
    if (strength == 0. || partMask == 0)
        return {std::move(result), false};

    cv::Mat delta;
    bool usedOpenCl = false;
    if (preferOpenCl && cv::ocl::useOpenCL() && (cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU)) {
        try {
            delta = observedEdgeDelta<cv::UMat>(guide, candidate);
            usedOpenCl = true;
        } catch (const cv::Exception&) {
            delta.release();
        }
    }
    if (delta.empty())
        delta = observedEdgeDelta<cv::Mat>(guide, candidate);

    const cv::Mat partWeights = partMask ? boostPartWeights(*partMask) : cv::Mat{};
    for (int row = 0; row < delta.rows; ++row) {
        const auto* effect = delta.ptr<float>(row);
        const auto* local = partMask ? partWeights.ptr<float>(row) : nullptr;
        auto* destination = result.ptr<cv::Vec3b>(row + boostCrop.y) + boostCrop.x;
        const float dy = (row + boostCrop.y - 275.f) / 181.f;
        for (int col = 0; col < delta.cols; ++col) {
            const float dx = (col + boostCrop.x - 253.f) / 201.f;
            const float weight = std::max(0.f, 1.f - dx*dx - dy*dy);
            const float change = static_cast<float>(strength) * weight * effect[col];
            for (int c = 0; c < 3; ++c) {
                auto& original = destination[col][c];
                const auto boosted = cv::saturate_cast<unsigned char>(original + change);
                original = local ? cv::saturate_cast<unsigned char>(original + (boosted - original)*local[col]) : boosted;
            }
        }
    }
    return {std::move(result), usedOpenCl};
}

cv::Mat retainScreenPartStructure(const cv::Mat& previous, const cv::Mat& candidate, std::size_t part) {
    if (previous.type() != CV_8UC3 || previous.size() != cv::Size(cropSize, cropSize) ||
        candidate.type() != previous.type() || candidate.size() != previous.size())
        throw std::invalid_argument("Part structure retention requires aligned 512 by 512 BGR images");
    const auto [x, y, rx, ry] = portraitPartGeometry.at(part);
    const int width = static_cast<int>(std::ceil(1.25 * rx));
    const int height = static_cast<int>(std::ceil(1.25 * ry));
    const cv::Rect region(x-width, y-height, 2*width+1, 2*height+1);
    // Keep a halo for the Gaussian before cropping the signed detail difference.
    const cv::Rect padded(region.x-20, region.y-20, region.width+40, region.height+40);
    cv::Mat old, next;
    previous(padded).convertTo(old, CV_32F);
    candidate(padded).convertTo(next, CV_32F);
    const cv::Mat delta = old - next;
    const cv::Mat detail = delta - blur(delta, 4.8);
    auto result = candidate.clone();
    for (int row = 0; row < region.height; ++row) {
        const auto* change = detail.ptr<cv::Vec3f>(row + 20) + 20;
        auto* output = result.ptr<cv::Vec3b>(row + region.y) + region.x;
        const float dy = (row - height) / static_cast<float>(ry);
        for (int col = 0; col < region.width; ++col) {
            const float dx = (col - width) / static_cast<float>(rx);
            const float smooth = std::clamp((1.25f - std::sqrt(dx*dx + dy*dy)) / .48f, 0.f, 1.f);
            const float weight = .94f * smooth*smooth*(3.f - 2.f*smooth);
            for (int c = 0; c < 3; ++c)
                output[col][c] = cv::saturate_cast<unsigned char>(output[col][c] + weight*change[col][c]);
        }
    }
    return result;
}

}
