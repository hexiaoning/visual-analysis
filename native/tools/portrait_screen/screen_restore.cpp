#include "screen_restore.h"
#include <opencv2/core/ocl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace visual::screen {
namespace {

constexpr int tileSide = 160;
constexpr int stride = 80;
constexpr int halfTile = tileSide / 2;
constexpr int margin = 64;
constexpr double pi = std::numbers::pi_v<double>;

struct Peak {
    cv::Point point;
    float power;
    float support;
};

void checkBgr(const cv::Mat& source) {
    if (source.empty() || source.type() != CV_8UC3) {
        throw std::invalid_argument("Screen restoration expects an 8-bit BGR image");
    }
}

cv::Mat unit(const cv::Mat& image) {
    cv::Mat result;
    image.convertTo(result, CV_32F, 1. / 255.);
    return result;
}

cv::Mat gaussian(const cv::Mat& image, double radius) {
    cv::Mat result;
    cv::GaussianBlur(image, result, {}, radius, radius, cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED);
    return result;
}

cv::Mat linearBgr(const cv::Mat& image) {
    static const cv::Mat lut = [] {
        cv::Mat table(1, 256, CV_32F);
        for (int i = 0; i < 256; ++i) {
            const float value = i / 255.f;
            table.at<float>(i) = value <= .04045f ? value / 12.92f : std::pow((value + .055f) / 1.055f, 2.4f);
        }
        return table;
    }();
    cv::Mat linear;
    cv::LUT(image, lut, linear);
    return linear;
}

unsigned char srgbByte(float value) {
    const float clipped = std::clamp(value, 0.f, 1.f);
    const float encoded = clipped <= .0031308f ? 12.92f * clipped : 1.055f * std::pow(clipped, 1.f / 2.4f) - .055f;
    return cv::saturate_cast<unsigned char>(encoded * 255.f);
}

void carrierComponents(cv::Size shape, cv::Point2f frequency, cv::Mat& cosine, cv::Mat& sine) {
    cosine.create(shape, CV_32FC3);
    sine.create(shape, CV_32FC3);
    for (int y = 0; y < shape.height; ++y) {
        auto* real = cosine.ptr<cv::Vec3f>(y);
        auto* imaginary = sine.ptr<cv::Vec3f>(y);
        for (int x = 0; x < shape.width; ++x) {
            const float angle = static_cast<float>(2. * pi) * (frequency.x * x + frequency.y * y);
            real[x] = cv::Vec3f::all(std::cos(angle));
            imaginary[x] = cv::Vec3f::all(std::sin(angle));
        }
    }
}

void subtractCarrier(cv::Mat& scene, cv::Point2f frequency) {
    cv::Mat cosine, sine;
    carrierComponents(scene.size(), frequency, cosine, sine);
    const cv::Mat local = scene - gaussian(scene, 2.);
    const cv::Mat real = 2.f * gaussian(local.mul(cosine), 10.);
    const cv::Mat imaginary = 2.f * gaussian(local.mul(sine), 10.);
    const cv::Mat smoothReal = gaussian(real, 16.);
    const cv::Mat smoothImaginary = gaussian(imaginary, 16.);
    cv::Mat amplitude, smoothAmplitude;
    cv::sqrt(real.mul(real) + imaginary.mul(imaginary), amplitude);
    cv::sqrt(smoothReal.mul(smoothReal) + smoothImaginary.mul(smoothImaginary), smoothAmplitude);
    const cv::Mat localAmplitude = gaussian(amplitude, 16.);
    for (int y = 0; y < scene.rows; ++y) {
        auto* sceneRow = scene.ptr<float>(y);
        const auto* a = real.ptr<float>(y);
        const auto* b = imaginary.ptr<float>(y);
        const auto* c = cosine.ptr<float>(y);
        const auto* s = sine.ptr<float>(y);
        const auto* amp = amplitude.ptr<float>(y);
        const auto* coherenceNumerator = smoothAmplitude.ptr<float>(y);
        const auto* coherenceDenominator = localAmplitude.ptr<float>(y);
        for (int x = 0; x < 3 * scene.cols; ++x) {
            const float coherence = coherenceNumerator[x] / std::max(coherenceDenominator[x], 1.e-6f);
            const float confidence = std::clamp((coherence - .26f) / .49f, 0.f, 1.f)
                * std::clamp((amp[x] - .0015f) / .003f, 0.f, 1.f);
            sceneRow[x] -= .9f * confidence * (a[x] * c[x] + b[x] * s[x]);
        }
    }
}

std::vector<int> positions(int length) {
    std::vector<int> values;
    for (int i = 0; i <= length - tileSide; i += stride) {
        values.push_back(i);
    }
    if (values.back() != length - tileSide) {
        values.push_back(length - tileSide);
    }
    return values;
}

bool exposed(const cv::Mat& patch) {
    cv::Scalar mean, sd;
    cv::meanStdDev(patch, mean, sd);
    const double gray = (mean[0] + mean[1] + mean[2]) / 3.;
    double variance = 0.;
    for (int channel = 0; channel < 3; ++channel) {
        variance += sd[channel] * sd[channel] + std::pow(mean[channel] - gray, 2);
    }
    return gray > .045 && gray < .97 && variance / 3. > .028 * .028;
}

cv::Mat hann(int width, int height) {
    cv::Mat result(height, width, CV_32F);
    for (int y = 0; y < height; ++y) {
        auto* row = result.ptr<float>(y);
        const double vertical = .5 - .5 * std::cos(2. * pi * y / (height - 1));
        for (int x = 0; x < width; ++x) {
            row[x] = static_cast<float>(vertical * (.5 - .5 * std::cos(2. * pi * x / (width - 1))));
        }
    }
    return result;
}

cv::Mat power(const cv::Mat& channel, const cv::Mat& taper) {
    cv::Mat complex, components[2];
    cv::dft(channel.mul(taper), complex, cv::DFT_COMPLEX_OUTPUT);
    cv::split(complex, components);
    return components[0].mul(components[0]) + components[1].mul(components[1]);
}

cv::Mat detailPower(const cv::Mat& patch, const cv::Mat& taper) {
    const cv::Mat detail = patch - gaussian(patch, 1.5);
    cv::Mat bgr[3];
    cv::split(detail, bgr);
    cv::Mat spectrum = power((bgr[0] + bgr[1] + bgr[2]) / 3., taper)
        + .55 * power(bgr[1] - bgr[2], taper) + .55 * power(bgr[0] - bgr[1], taper);
    spectrum += .026;
    cv::log(spectrum, spectrum);
    cv::Mat centered(spectrum.size(), CV_32F);
    for (int y = 0; y < tileSide; ++y) {
        const auto* row = spectrum.ptr<float>((y + halfTile) % tileSide);
        auto* dst = centered.ptr<float>(y);
        std::copy_n(row + halfTile, halfTile, dst);
        std::copy_n(row, halfTile, dst + halfTile);
    }
    return centered - gaussian(centered, 2.2);
}

std::vector<Peak> recurring(const std::vector<cv::Mat>& spectra) {
    cv::Mat mean = cv::Mat::zeros(tileSide, tileSide, CV_32F);
    cv::Mat support = cv::Mat::zeros(tileSide, tileSide, CV_32F);
    cv::Mat raised, mask;
    const cv::Mat voteWindow = cv::Mat::ones(7, 7, CV_8U);
    for (const auto& score : spectra) {
        mean += score;
        cv::dilate(score, raised, voteWindow);
        cv::compare(raised, 1.45, mask, cv::CMP_GE);
        cv::accumulate(mask, support);
    }
    mean /= static_cast<double>(spectra.size());
    support /= 255. * static_cast<double>(spectra.size());
    cv::dilate(mean, raised, cv::Mat::ones(9, 9, CV_8U));
    std::vector<Peak> all;
    for (int y = 0; y < tileSide; ++y) {
        for (int x = 0; x < tileSide; ++x) {
            const cv::Point centered(x - halfTile, y - halfTile);
            const double radius = cv::norm(centered);
            const float strength = mean.at<float>(y, x);
            const float votes = support.at<float>(y, x);
            if (radius > 12. && radius < 72. && (centered.x > 1 || (std::abs(centered.x) <= 1 && centered.y > 0))
                && strength == raised.at<float>(y, x) && strength > .86f && votes >= .60f) {
                all.push_back({{x, y}, strength, votes});
            }
        }
    }
    std::stable_sort(all.begin(), all.end(), [](const Peak& a, const Peak& b) {
        return a.power == b.power ? a.support > b.support : a.power > b.power;
    });
    std::vector<Peak> distinct;
    for (const auto& peak : all) {
        if (std::none_of(distinct.begin(), distinct.end(), [&](const Peak& p) {
            return cv::norm(peak.point - p.point) < 6.;
        })) {
            distinct.push_back(peak);
            if (distinct.size() == 5) {
                break;
            }
        }
    }
    return distinct;
}

float median(std::vector<float>& numbers) {
    std::sort(numbers.begin(), numbers.end());
    const size_t mid = numbers.size() / 2;
    return numbers.size() % 2 ? numbers[mid] : (numbers[mid - 1] + numbers[mid]) * .5f;
}

cv::Point2f refine(const std::vector<cv::Mat>& spectra, cv::Point guess) {
    std::vector<float> horizontal, vertical;
    const cv::Rect box(guess.x - 3, guess.y - 3, 7, 7);
    for (const auto& score : spectra) {
        double top;
        cv::Point at;
        cv::minMaxLoc(score(box), nullptr, &top, nullptr, &at);
        if (top < 1.5) {
            continue;
        }
        at += box.tl();
        auto offset = [&](cv::Point step) {
            const float left = score.at<float>(at - step);
            const float right = score.at<float>(at + step);
            return std::clamp(.5f * (left - right) /
                std::min(left + right - 2.f * static_cast<float>(top), -1.e-4f), -.45f, .45f);
        };
        horizontal.push_back((at.x + offset({1, 0}) - halfTile) / tileSide);
        vertical.push_back((at.y + offset({0, 1}) - halfTile) / tileSide);
    }
    if (horizontal.empty()) {
        return cv::Point2f(guess - cv::Point(halfTile, halfTile)) * (1.f / tileSide);
    }
    return {median(horizontal), median(vertical)};
}

double sinc(double value) {
    return std::abs(value) < 1.e-8 ? 1. : std::sin(pi * value) / (pi * value);
}

std::vector<cv::Point2d> mapFrequencies(const Peaks& peaks, const cv::Matx23d& affine) {
    const cv::Matx22d transform{affine(0, 0), affine(1, 0), affine(0, 1), affine(1, 1)};
    if (std::abs(cv::determinant(transform)) < 1.e-8) {
        throw std::invalid_argument("Screen alignment is singular");
    }
    const auto inverse = transform.inv();
    std::vector<cv::Point2d> values;
    const auto insert = [&](cv::Point2d point) {
        const cv::Vec2d candidate = inverse * cv::Vec2d(point.x, point.y);
        point = {candidate[0] - std::round(candidate[0]), candidate[1] - std::round(candidate[1])};
        if (point.x < 0. || (point.x == 0. && point.y < 0.)) {
            point *= -1.;
        }
        const double norm = cv::norm(point);
        if (norm < .045 || norm > .48 || std::any_of(values.begin(), values.end(), [&](auto p) {
            return cv::norm(p - point) < .012;
        })) {
            return;
        }
        values.push_back(point);
    };
    std::vector<cv::Point2d> observed;
    for (auto peak : peaks.periods) {
        observed.emplace_back(peak);
    }
    for (auto peak : peaks.frequencies) {
        observed.emplace_back(peak);
    }
    for (auto peak : observed) {
        insert(peak);
    }
    for (auto peak : observed) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                if (x == 0 && y == 0) {
                    continue;
                }
                const cv::Point2d shifted = peak + cv::Point2d(x, y);
                const double fraction = sinc(shifted.x) * sinc(shifted.y) /
                    (sinc(peak.x) * sinc(peak.y));
                if (fraction * fraction >= .13) {
                    insert(shifted);
                }
            }
        }
    }
    return values;
}

cv::Mat band(cv::Size size, const std::vector<cv::Point2d>& frequencies, double radius, bool half) {
    cv::Mat weights = cv::Mat::zeros(size.height, half ? size.width / 2 + 1 : size.width, CV_32F);
    for (auto f : frequencies) {
        for (double sign : {-1., 1.}) {
            for (int y = 0; y < weights.rows; ++y) {
                auto* w = weights.ptr<float>(y);
                const double dy = std::remainder(y / double(size.height) - sign * f.y, 1.);
                for (int x = 0; x < weights.cols; ++x) {
                    const double dx = std::remainder(x / double(size.width) - sign * f.x, 1.);
                    w[x] = std::max(w[x], static_cast<float>(std::exp(-(dx * dx + dy * dy) / (2. * radius * radius))));
                }
            }
        }
    }
    return weights;
}

double bandRms(const cv::Mat& image, const cv::Mat& mask, const cv::Mat& taper) {
    const cv::Mat clip = image(cv::Rect(104, 128, 304, 320));
    cv::Mat values[3];
    cv::split(clip - gaussian(clip, 2.), values);
    const cv::Rect half{0, 0, mask.cols, mask.rows};
    double total = 0.;
    for (const auto& channel : values) {
        total += cv::sum(power(channel, taper)(half).mul(mask))[0];
    }
    return std::sqrt(2. * total / (clip.total() * cv::sum(taper.mul(taper))[0] * 3.));
}

cv::Mat cleanGray(const cv::Mat& bgr, const cv::Mat& response) {
    cv::Mat gray, extended, spectrum, part[2];
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    cv::copyMakeBorder(gray, extended, margin, margin, margin, margin, cv::BORDER_REFLECT_101);
    cv::dft(extended, spectrum, cv::DFT_COMPLEX_OUTPUT);
    cv::split(spectrum, part);
    part[0] = part[0].mul(response);
    part[1] = part[1].mul(response);
    cv::merge(part, 2, spectrum);
    cv::idft(spectrum, extended, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    return extended(cv::Rect(margin, margin, gray.cols, gray.rows)).clone();
}

double centralRms(const cv::Mat& source) {
    const cv::Mat core = source(cv::Rect(120, 146, 270, 280));
    return cv::norm(core, cv::NORM_L2) / std::sqrt(static_cast<double>(core.total()));
}

}

Peaks detect(const cv::Mat& nativeBgr) {
    checkBgr(nativeBgr);
    Peaks result;
    if (nativeBgr.rows < tileSide || nativeBgr.cols < tileSide) {
        return result;
    }
    const cv::Mat pixels = unit(nativeBgr);
    const cv::Mat window = hann(tileSide, tileSide);
    std::vector<cv::Mat> spectra;
    for (int y : positions(pixels.rows)) {
        for (int x : positions(pixels.cols)) {
            const cv::Mat patch = pixels(cv::Rect(x, y, tileSide, tileSide));
            if (exposed(patch)) {
                spectra.push_back(detailPower(patch, window));
            }
        }
    }
    if (spectra.size() < 5) {
        return result;
    }
    std::vector<std::pair<cv::Point2f, float>> chosen;
    for (const auto& peak : recurring(spectra)) {
        const auto integer = cv::Point2f(peak.point - cv::Point(halfTile, halfTile)) * (1.f / tileSide);
        if (peak.power >= 1.f) {
            result.frequencies.push_back(integer);
        }
        const auto exact = refine(spectra, peak.point);
        if (peak.power >= 1.22f && cv::norm(exact) >= .105) {
            chosen.emplace_back(exact, peak.power);
        }
    }
    if (chosen.empty()) {
        return result;
    }
    result.periods.push_back(chosen.front().first);
    double best = 0.;
    for (size_t i = 0; i < chosen.size(); ++i) {
        for (size_t j = i + 1; j < chosen.size(); ++j) {
            const auto& [a, s] = chosen[i];
            const auto& [b, t] = chosen[j];
            const double oblique = std::abs(a.cross(b)) / (cv::norm(a) * cv::norm(b));
            const double reading = (s + t) * (.82 + .18 * oblique);
            if (oblique >= .64 && reading > best) {
                result.periods = {a, b};
                best = reading;
            }
        }
    }
    return result;
}

cv::Mat averagePeriods(const cv::Mat& image, const Peaks& peaks) {
    checkBgr(image);
    if (peaks.periods.empty()) {
        return image.clone();
    }
    if (peaks.periods.size() > 2) {
        throw std::invalid_argument("At most two screen directions can be sampled");
    }
    cv::Mat measured(static_cast<int>(peaks.periods.size()), 2, CV_32F);
    for (int i = 0; i < measured.rows; ++i) {
        measured.at<float>(i, 0) = peaks.periods[i].x;
        measured.at<float>(i, 1) = peaks.periods[i].y;
    }
    cv::Mat inverse;
    cv::invert(measured, inverse, cv::DECOMP_SVD);
    constexpr std::array<float, 4> phases{-.375f, -.125f, .125f, .375f};
    std::vector<cv::Point2f> shifts{{0.f, 0.f}};
    for (int j = 0; j < inverse.cols; ++j) {
        const cv::Point2f direction(inverse.at<float>(0, j), inverse.at<float>(1, j));
        std::vector<cv::Point2f> next;
        for (const auto& prior : shifts) {
            for (float phase : phases) {
                next.push_back(prior + phase * direction);
            }
        }
        shifts = std::move(next);
    }
    const cv::Mat linear = linearBgr(image);
    cv::Mat sampled;
    cv::Mat accumulated = cv::Mat::zeros(image.size(), CV_32FC3), coordinates(image.size(), CV_32FC2);
    for (auto shift : shifts) {
        for (int y = 0; y < image.rows; ++y) {
            auto* row = coordinates.ptr<cv::Point2f>(y);
            for (int x = 0; x < image.cols; ++x) {
                row[x] = {x + shift.x, y + shift.y};
            }
        }
        cv::remap(linear, sampled, coordinates, cv::noArray(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        accumulated += sampled;
    }
    cv::Mat output(image.size(), CV_8UC3);
    const float count = static_cast<float>(shifts.size());
    for (int y = 0; y < image.rows; ++y) {
        const auto* src = linear.ptr<float>(y);
        const auto* avg = accumulated.ptr<float>(y);
        auto* dst = output.ptr<unsigned char>(y);
        for (int x = 0; x < 3 * image.cols; ++x) {
            dst[x] = srgbByte(src[x] + .86f * (avg[x] / count - src[x]));
        }
    }
    return output;
}

namespace {

std::optional<cv::Mat> fineOpenCl(const cv::Mat& raw, const cv::Mat& average) {
    if (raw.size() != cv::Size(512, 512) || !cv::ocl::useOpenCL() ||
        !(cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU)) {
        return std::nullopt;
    }
    static const cv::ocl::ProgramSource program("portrait", "fine_luminance", R"CLC(
        int reflect101(int x, int side) { return x < 0 ? -x : (x >= side ? 2*side-x-2 : x); }
        __kernel void horizontal(__global const uchar* raw, __global const uchar* average, __global float* out,
                                  __global const float* taps, int width, int height, int rp, int ap, int op) {
            const int index = get_global_id(0), x = index % width, y = index / width;
            if (y >= height) return;
            float correction = 0;
            for (int i = -9; i <= 9; ++i) {
                const int at = 3*reflect101(x+i, width);
                const float3 diff = convert_float3(vload3(0, raw+y*rp+at)) -
                                    convert_float3(vload3(0, average+y*ap+at));
                correction += dot(diff, (float3)(.114f, .587f, .299f))*taps[i+9];
            }
            out[y*op+x] = correction;
        }
        __kernel void vertical(__global const float* rows, __global const uchar* average, __global uchar* out,
                                __global const float* taps, int width, int height, int mp, int ap, int op) {
            const int index = get_global_id(0), x = index % width, y = index / width;
            if (y >= height) return;
            float3 result = convert_float3(vload3(0, average+y*ap+3*x));
            for (int i = -9; i <= 9; ++i) result += rows[reflect101(y+i,height)*mp+x]*taps[i+9];
            vstore3(convert_uchar3_sat_rte(result), 0, out+y*op+3*x);
        }
    )CLC", "");
    try {
        cv::ocl::Kernel horizontal("horizontal", program), vertical("vertical", program);
        if (horizontal.empty() || vertical.empty()) {
            return std::nullopt;
        }
        static const cv::Mat weights = cv::getGaussianKernel(19, 2.2, CV_32F);
        cv::UMat first, second, taps, partial(raw.size(), CV_32F), final(raw.size(), CV_8UC3);
        raw.copyTo(first);
        average.copyTo(second);
        weights.copyTo(taps);
        using Arg = cv::ocl::KernelArg;
        horizontal.args(Arg::PtrReadOnly(first), Arg::PtrReadOnly(second), Arg::PtrWriteOnly(partial), Arg::PtrReadOnly(taps),
                        raw.cols, raw.rows, static_cast<int>(first.step), static_cast<int>(second.step),
                        static_cast<int>(partial.step / sizeof(float)));
        vertical.args(Arg::PtrReadOnly(partial), Arg::PtrReadOnly(second), Arg::PtrWriteOnly(final), Arg::PtrReadOnly(taps),
                      raw.cols, raw.rows, static_cast<int>(partial.step / sizeof(float)), static_cast<int>(second.step),
                      static_cast<int>(final.step));
        std::size_t cells = raw.total();
        if (!horizontal.run(1, &cells, nullptr, true) || !vertical.run(1, &cells, nullptr, true)) {
            return std::nullopt;
        }
        cv::Mat output;
        final.copyTo(output);
        return output;
    } catch (const cv::Exception&) {
        return std::nullopt;
    }
}

} // namespace

FineScreenCorrection retainLowFrequencies(const cv::Mat& raw, const cv::Mat& average, bool preferOpenCl) {
    checkBgr(raw);
    checkBgr(average);
    if (raw.size() != average.size()) {
        throw std::invalid_argument("Fine screen correction requires crops on the same grid");
    }
    if (preferOpenCl) {
        if (auto accelerated = fineOpenCl(raw, average))
            return {std::move(*accelerated), true};
    }
    cv::Mat difference, brightness, correction, corrected;
    cv::subtract(raw, average, difference, cv::noArray(), CV_32F);
    cv::cvtColor(difference, brightness, cv::COLOR_BGR2GRAY);
    cv::cvtColor(gaussian(brightness, 2.2), correction, cv::COLOR_GRAY2BGR);
    cv::add(average, correction, corrected, cv::noArray(), CV_8U);
    return {std::move(corrected), false};
}

namespace {

std::optional<ScreenScaleCandidates> scalesOpenCl(const cv::Mat& base) {
    if (!cv::ocl::useOpenCL() || !(cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU)) {
        return std::nullopt;
    }
    static const cv::ocl::ProgramSource program("portrait", "luminance_scales", R"CLC(
        int reflect101(int p) { return p < 0 ? -p : (p >= 512 ? 1022-p : p); }
        __kernel void luminance(__global const uchar* bgr, int bp, __global float* out, int op) {
            const int x = get_global_id(0), y = get_global_id(1);
            out[y*op+x] = dot(convert_float3(vload3(0, bgr+y*bp+3*x)), (float3)(.114f, .587f, .299f));
        }
        __kernel void rows(__global const float* gray, int gp, __global float4* out, int op,
                           __global const float4* taps) {
            const int x = get_global_id(0), y = get_global_id(1);
            float4 sum = 0;
            for (int i = -36; i <= 36; ++i) sum += gray[y*gp+reflect101(x+i)] * taps[i+36];
            out[y*op+x] = sum;
        }
        __kernel void finish(__global const uchar* base, int bp, __global const float* gray, int gp,
                             __global const float4* partial, int pp, __global const float4* taps,
                             __global uchar* moderate, int mp, __global uchar* broad, int wp,
                             __global uchar* contours, int cp) {
            const int x = get_global_id(0), y = get_global_id(1);
            const float2 face = (float2)(x-254.f, y-306.f)/169.f;
            const float alpha = clamp((1.33f-length(face))/.33f, 0.f, 1.f);
            const float3 bgr = convert_float3(vload3(0, base+y*bp+3*x));
            float4 filtered = 0;
            if (alpha > 0) {
                for (int i = -36; i <= 36; ++i) filtered += partial[reflect101(y+i)*pp+x] * taps[i+36];
            }
            const float mid = filtered.x-filtered.y, contour = filtered.y-filtered.z;
            const float fine = gray[y*gp+x]-filtered.x;
            const float m = alpha * clamp(1.25f*mid+.32f*contour, -30.f, 30.f);
            const float w = alpha * clamp(.55f*fine+1.85f*mid+.65f*contour, -30.f, 30.f);
            const float c = alpha * clamp(1.65f*mid+1.25f*contour, -30.f, 30.f);
            vstore3(convert_uchar3_sat_rte(bgr+m), 0, moderate+y*mp+3*x);
            vstore3(convert_uchar3_sat_rte(bgr+w), 0, broad+y*wp+3*x);
            vstore3(convert_uchar3_sat_rte(bgr+c), 0, contours+y*cp+3*x);
        }
    )CLC", "");
    static const cv::Mat taps = [] {
        cv::Mat result = cv::Mat::zeros(1, 73, CV_32FC4);
        constexpr std::array widths{11, 29, 73};
        constexpr std::array sigmas{1.2, 3.4, 9.};
        for (int c = 0; c < 3; ++c) {
            const cv::Mat weights = cv::getGaussianKernel(widths[c], sigmas[c], CV_32F);
            for (int i = 0; i < widths[c]; ++i) {
                result.at<cv::Vec4f>(0, i + (73 - widths[c]) / 2)[c] = weights.at<float>(i);
            }
        }
        return result;
    }();
    try {
        cv::ocl::Kernel luminance("luminance", program), rows("rows", program), finish("finish", program);
        if (luminance.empty() || rows.empty() || finish.empty()) {
            return std::nullopt;
        }
        cv::UMat bytes, weights;
        cv::UMat gray(base.size(), CV_32F), partial(base.size(), CV_32FC4);
        cv::UMat moderate(base.size(), CV_8UC3), broad(base.size(), CV_8UC3), contours(base.size(), CV_8UC3);
        base.copyTo(bytes);
        taps.copyTo(weights);
        const auto componentStride = [](const cv::UMat& image) {
            return static_cast<int>(image.step / image.elemSize1());
        };
        using Arg = cv::ocl::KernelArg;
        luminance.args(Arg::PtrReadOnly(bytes), componentStride(bytes), Arg::PtrWriteOnly(gray), componentStride(gray));
        rows.args(Arg::PtrReadOnly(gray), componentStride(gray), Arg::PtrWriteOnly(partial), componentStride(partial) / 4,
                  Arg::PtrReadOnly(weights));
        finish.args(Arg::PtrReadOnly(bytes), componentStride(bytes), Arg::PtrReadOnly(gray), componentStride(gray),
                    Arg::PtrReadOnly(partial), componentStride(partial) / 4, Arg::PtrReadOnly(weights),
                    Arg::PtrWriteOnly(moderate), componentStride(moderate), Arg::PtrWriteOnly(broad), componentStride(broad),
                    Arg::PtrWriteOnly(contours), componentStride(contours));
        std::size_t grid[]{512, 512};
        if (!luminance.run(2, grid, nullptr, false) || !rows.run(2, grid, nullptr, false) ||
            !finish.run(2, grid, nullptr, true)) {
            return std::nullopt;
        }
        ScreenScaleCandidates candidates;
        moderate.copyTo(candidates.moderate);
        broad.copyTo(candidates.broad);
        contours.copyTo(candidates.contours);
        candidates.usedOpenCl = true;
        return candidates;
    } catch (const cv::Exception&) {
        return std::nullopt;
    }
}

} // namespace

ScreenScaleCandidates emphasizeLuminanceScales(const cv::Mat& base, bool preferOpenCl) {
    checkBgr(base);
    if (base.size() != cv::Size(512, 512)) {
        throw std::invalid_argument("Luminance scale correction requires a 512 by 512 crop");
    }
    if (preferOpenCl) {
        if (auto accelerated = scalesOpenCl(base))
            return std::move(*accelerated);
    }
    cv::Mat brightness, floating;
    base.convertTo(floating, CV_32F);
    cv::cvtColor(floating, brightness, cv::COLOR_BGR2GRAY);
    const cv::Mat shortScale = gaussian(brightness, 1.2);
    const cv::Mat middleScale = gaussian(brightness, 3.4);
    const cv::Mat longScale = gaussian(brightness, 9.);
    ScreenScaleCandidates result{base.clone(), base.clone(), base.clone(), false};
    for (int y = 0; y < base.rows; ++y) {
        for (int x = 0; x < base.cols; ++x) {
            const float u = (x - 254.f) / 169.f, v = (y - 306.f) / 169.f;
            const float alpha = std::clamp((1.33f - std::sqrt(u*u + v*v)) / .33f, 0.f, 1.f);
            const float fine = brightness.at<float>(y, x) - shortScale.at<float>(y, x);
            const float mid = shortScale.at<float>(y, x) - middleScale.at<float>(y, x);
            const float contour = middleScale.at<float>(y, x) - longScale.at<float>(y, x);
            const float m = alpha * std::clamp(1.25f * mid + .32f * contour, -30.f, 30.f);
            const float w = alpha * std::clamp(.55f * fine + 1.85f * mid + .65f * contour, -30.f, 30.f);
            const float shape = alpha * std::clamp(1.65f * mid + 1.25f * contour, -30.f, 30.f);
            const auto pixel = base.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c) {
                result.moderate.at<cv::Vec3b>(y, x)[c] = cv::saturate_cast<unsigned char>(pixel[c] + m);
                result.broad.at<cv::Vec3b>(y, x)[c] = cv::saturate_cast<unsigned char>(pixel[c] + w);
                result.contours.at<cv::Vec3b>(y, x)[c] = cv::saturate_cast<unsigned char>(pixel[c] + shape);
            }
        }
    }
    return result;
}

namespace {

cv::Mat veilAndDefocus(const cv::Mat& image) {
    cv::Mat floating, y, spectrum;
    image.convertTo(floating, CV_32F);
    cv::cvtColor(floating, y, cv::COLOR_BGR2GRAY);
    cv::dct(y, spectrum);
    static const cv::Mat response = [] {
        cv::Mat filter(512, 512, CV_32F);
        for (int row = 0; row < filter.rows; ++row) {
            for (int col = 0; col < filter.cols; ++col) {
                constexpr float frequencyScale = 4.8f / 1024.f;
                const float x = col * frequencyScale, z = row * frequencyScale;
                const float squared = x*x + z*z;
                const float blur = std::exp(static_cast<float>(-2. * pi * pi) * squared);
                filter.at<float>(row, col) = blur / (blur*blur + .12f*squared/(.003f+squared));
            }
        }
        return filter;
    }();
    cv::Mat recovered;
    cv::idct(spectrum.mul(response), recovered);

    cv::Mat light;
    cv::pow(unit(image), 2.2, light);
    std::vector<cv::Mat> channels;
    cv::split(light, channels);
    cv::Mat dark, eroded, veil;
    cv::min(channels[0], channels[1], dark);
    cv::min(dark, channels[2], dark);
    const auto aperture = cv::getStructuringElement(cv::MORPH_ELLIPSE, {53, 53});
    cv::erode(dark, eroded, aperture);
    veil = gaussian(eroded, 22.);

    cv::Mat result(image.size(), CV_8UC3);
    for (int row = 0; row < result.rows; ++row) {
        for (int col = 0; col < result.cols; ++col) {
            const float x = (col - 254.f)/169.f, z = (row - 306.f)/169.f;
            const float a = std::clamp((1.33f - std::hypot(x, z))/.33f, 0.f, 1.f);
            const float flare = std::clamp(.58f * veil.at<float>(row, col), 0.f, .14f);
            const float correction = a * std::clamp(recovered.at<float>(row, col) - y.at<float>(row, col), -34.f, 34.f);
            const auto pixel = light.at<cv::Vec3f>(row, col);
            auto& dst = result.at<cv::Vec3b>(row, col);
            for (int c = 0; c < 3; ++c) {
                const float adjusted = std::max(0.f, pixel[c] - flare)/(1.f-flare);
                const auto encoded = cv::saturate_cast<unsigned char>(255.f * std::pow(adjusted, 1.f/2.2f));
                dst[c] = cv::saturate_cast<unsigned char>(encoded + correction);
            }
        }
    }
    return result;
}

} // namespace

cv::Mat veilEyesCandidate(const cv::Mat& image) {
    checkBgr(image);
    if (image.size() != cv::Size(512, 512))
        throw std::invalid_argument("Veil and eye correction requires a 512 by 512 crop");
    auto base = veilAndDefocus(image);
    cv::Mat floating, y;
    base.convertTo(floating, CV_32F);
    cv::cvtColor(floating, y, cv::COLOR_BGR2GRAY);
    const auto mid = gaussian(y, 3.4);
    const cv::Mat correction = .85f * (1.35f * (gaussian(y, 1.2) - mid) + .95f * (mid - gaussian(y, 9.)));
    // Two symmetric, raised-cosine windows taper to the underlying deconvolution.
    for (int row = 185; row < 296; ++row) {
        for (int col = 116; col < 397; ++col) {
            const float eyeX = std::min(std::abs(col - 192.f), std::abs(col - 320.f)) / 38.f;
            const float eyeY = (row - 240.f) / 24.f;
            const float phase = std::clamp((1.66f - std::hypot(eyeX, eyeY))/.63f, 0.f, 1.f);
            const float taper = .5f - .5f * std::cos(static_cast<float>(pi) * phase);
            const float delta = taper * std::clamp(correction.at<float>(row, col), -29.f, 29.f);
            auto& dst = base.at<cv::Vec3b>(row, col);
            for (int c = 0; c < 3; ++c)
                dst[c] = cv::saturate_cast<unsigned char>(dst[c] + delta);
        }
    }
    return base;
}

cv::Mat mergeCameraPortrait(const cv::Mat& corrected, const cv::Mat& restored) {
    checkBgr(corrected);
    checkBgr(restored);
    if (corrected.size() != cv::Size(512, 512) || restored.size() != corrected.size())
        throw std::invalid_argument("Camera portrait refinement requires two aligned 512 by 512 crops");
    cv::Mat blended, floating, y;
    cv::addWeighted(corrected, .62, restored, .38, 0., blended);
    blended.convertTo(floating, CV_32F);
    cv::cvtColor(floating, y, cv::COLOR_BGR2GRAY);
    const auto fine = gaussian(y, 1.2), mid = gaussian(y, 3.4), coarse = gaussian(y, 9.);
    const cv::Mat signal = .42f*(y-fine) + 1.3f*(fine-mid) + .95f*(mid-coarse);
    static const auto windows = [] {
        constexpr std::array<std::array<float, 4>, 4> parts{{
            {192.f, 240.f, 38.f, 24.f}, {320.f, 240.f, 38.f, 24.f},
            {257.f, 310.f, 34.f, 35.f}, {256.f, 373.f, 51.f, 26.f},
        }};
        cv::Mat weights(512, 512, CV_32F);
        for (int row = 0; row < weights.rows; ++row) {
            for (int col = 0; col < weights.cols; ++col) {
                float value = 0.f;
                for (const auto& [x, y, width, height] : parts) {
                    const float d = std::hypot((col-x)/width, (row-y)/height);
                    const float phase = std::clamp((1.8f-d)/.70f, 0.f, 1.f);
                    value = std::max(value, .5f-.5f*std::cos(static_cast<float>(pi)*phase));
                }
                weights.at<float>(row, col) = value;
            }
        }
        return weights;
    }();
    for (int row = 0; row < blended.rows; ++row) {
        for (int col = 0; col < blended.cols; ++col) {
            const float delta = windows.at<float>(row, col) * std::clamp(signal.at<float>(row, col), -35.f, 35.f);
            auto& pixel = blended.at<cv::Vec3b>(row, col);
            for (int c = 0; c < 3; ++c)
                pixel[c] = cv::saturate_cast<uchar>(pixel[c] + delta);
        }
    }
    return blended;
}

cv::Mat subtractCoherentCarrier(const cv::Mat& image, const Peaks& peaks) {
    checkBgr(image);
    if (peaks.periods.empty()) {
        return image.clone();
    }
    if (peaks.periods.size() > 2) {
        throw std::invalid_argument("At most two screen directions can be subtracted");
    }
    cv::Mat scene = linearBgr(image);
    for (const auto frequency : peaks.periods) {
        if (cv::norm(frequency) >= .105) {
            subtractCarrier(scene, frequency);
        }
    }
    cv::Mat result(image.size(), CV_8UC3);
    for (int y = 0; y < image.rows; ++y) {
        const auto* input = scene.ptr<float>(y);
        auto* output = result.ptr<unsigned char>(y);
        for (int x = 0; x < 3 * image.cols; ++x) {
            output[x] = srgbByte(input[x]);
        }
    }
    return result;
}

Selection selectBase(const cv::Mat& raw, const cv::Mat& previous, const cv::Mat& phase,
                     const Peaks& peaks, const cv::Matx23d& affine) {
    for (const auto& picture : {raw, previous, phase}) {
        checkBgr(picture);
        if (picture.size() != cv::Size(512, 512)) {
            throw std::invalid_argument("The aligned portrait must be 512 by 512");
        }
    }
    const auto bands = mapFrequencies(peaks, affine);
    if (bands.empty() || peaks.periods.empty()) {
        return {};
    }
    const cv::Mat rawF = unit(raw), baseF = unit(previous), phaseF = unit(phase);
    const cv::Mat atBand = band({304, 320}, bands, .010, true);
    const cv::Mat taper = hann(304, 320);
    Selection result;
    result.carrierRatio = bandRms(phaseF, atBand, taper) /
        std::max(bandRms(baseF, atBand, taper), 1.e-8);
    if (result.carrierRatio > .72) {
        return result;
    }
    const cv::Mat pass = 1.f - band({512 + 2 * margin, 512 + 2 * margin}, bands, .009, false);
    const cv::Mat observed = cleanGray(rawF, pass);
    const cv::Mat base = cleanGray(baseF, pass);
    const cv::Mat proposal = cleanGray(phaseF, pass);
    const auto midband = [](const cv::Mat& x) { return centralRms(gaussian(x, 2.) - gaussian(x, 6.5)); };
    const cv::Mat coarse = gaussian(observed, 5.);
    result.midbandRatio = midband(proposal) / std::max(midband(base), 1.e-8);
    result.baseCoarseError = centralRms(gaussian(base, 5.) - coarse);
    result.phaseCoarseError = centralRms(gaussian(proposal, 5.) - coarse);
    result.usePhase = result.midbandRatio >= .75 && result.phaseCoarseError <= result.baseCoarseError + .008;
    return result;
}

}
