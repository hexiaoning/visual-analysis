#include "two_tap_search.h"
#include "box_motion.h"
#include <opencv2/core/ocl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace portrait_selection {
namespace {

bool feasible_shift(const cv::Mat& observed, cv::Point shift, TwoTapWeights weights) {
    const auto feasible_chain = [&](cv::Point point) {
        std::array<int, 3> low{0, 0, 0};
        std::array<int, 3> high{255, 255, 255};
        while (point.x < observed.cols && point.y >= 0 && point.y < observed.rows) {
            const auto color = observed.at<cv::Vec3b>(point);
            for (int c = 0; c < 3; ++c) {
                const auto range = tap_detail::neighbor(color[c], {low[c], high[c]}, weights);
                const int next_low = std::max(0, range.low);
                const int next_high = std::min(255, range.high);
                if (next_low > next_high)
                    return false;
                low[c] = next_low;
                high[c] = next_high;
            }
            point += shift;
        }
        return true;
    };
    // Only start paths with no predecessor in the observation rectangle.
    for (int y = 0; y < observed.rows; ++y)
        for (int x = 0; x < shift.x; ++x)
            if (!feasible_chain({x, y}))
                return false;
    const int start_y = shift.y < 0 ? observed.rows + shift.y : 0;
    const int end_y = shift.y < 0 ? observed.rows : shift.y;
    for (int y = start_y; y < end_y; ++y)
        for (int x = shift.x; x < observed.cols; ++x)
            if (!feasible_chain({x, y}))
                return false;
    return true;
}

std::optional<std::vector<int>> scan_opencl(const cv::Mat& observed, const std::vector<cv::Point>& offsets,
                                           TwoTapWeights weights) {
    if (observed.total() < 16384 || offsets.size() < 64 ||
        observed.total() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3) ||
        !cv::ocl::useOpenCL() || !(cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU))
        return std::nullopt;
    static const cv::ocl::ProgramSource program("portrait", "two_tap_blind_scan", R"CLC(
        int3 floor_divide(int3 v, int d) {
            return v / d - select((int3)(0), (int3)(1), (v % d) < 0);
        }
        __kernel void scan(__global const uchar* image, __global const int* shifts, __global int* incompatible,
                           int width, int height, int stride, int paths, int model_count) {
            const int id = get_global_id(0), model = id / paths;
            if (model >= model_count) return;
            const int dx = shifts[2*model], dy = shifts[2*model+1];
            const int path = id % paths, left = dx*height, remaining_width = width-dx;
            if (path >= left + abs(dy)*remaining_width) return;
            int x, y;
            if (path < left) {
                x = path%dx;
                y = path/dx;
            } else {
                x = dx+(path-left)%remaining_width;
                y = (dy < 0 ? height+dy : 0) + (path-left)/remaining_width;
            }
            int3 low = (int3)(0), high = (int3)(255);
            for (; x < width && y >= 0 && y < height; x += dx, y += dy) {
                const int3 sample = convert_int3(vload3(0, image+y*stride+3*x));
                int3 next_low, next_high;
                if (FIRST_WEIGHT == SECOND_WEIGHT) {
                    next_low = max(0, 2*sample-1-high);
                    next_high = min(255, 2*sample-low);
                } else {
                    const int total = FIRST_WEIGHT + SECOND_WEIGHT;
                    const int3 center = total * sample;
                    next_low = max(0, -floor_divide(-center + total/2 + FIRST_WEIGHT*high, SECOND_WEIGHT));
                    next_high = min(255, floor_divide(center + (total-1)/2 - FIRST_WEIGHT*low, SECOND_WEIGHT));
                }
                if (any(next_low > next_high)) {
                    atomic_or((volatile __global int*)(incompatible+model), 1);
                    return;
                }
                low = next_low;
                high = next_high;
            }
        }
    )CLC", "");
    try {
        const auto options = "-D FIRST_WEIGHT=" + std::to_string(weights.first) +
                             " -D SECOND_WEIGHT=" + std::to_string(weights.second);
        cv::ocl::Kernel operation("scan", program, options);
        if (operation.empty())
            return std::nullopt;
        int paths = 0;
        for (const auto d : offsets)
            paths = std::max(paths, d.x * observed.rows + std::abs(d.y) * (observed.cols - d.x));
        constexpr std::size_t work_per_batch = 16'000'000;
        const auto batch_limit = std::max<std::size_t>(1, work_per_batch / paths);
        cv::UMat pixels;
        observed.copyTo(pixels);
        if (pixels.step > static_cast<std::size_t>(std::numeric_limits<int>::max() / pixels.rows))
            return std::nullopt;

        std::vector<int> rejected(offsets.size());
        for (std::size_t first = 0; first < offsets.size(); first += batch_limit) {
            const auto count = std::min(batch_limit, offsets.size() - first);
            std::vector<cv::Point> batch(offsets.begin() + first, offsets.begin() + first + count);
            cv::UMat shifts, bad(static_cast<int>(count), 1, CV_32S);
            cv::Mat(batch).copyTo(shifts);
            bad.setTo(0);
            operation.args(cv::ocl::KernelArg::PtrReadOnly(pixels), cv::ocl::KernelArg::PtrReadOnly(shifts),
                           cv::ocl::KernelArg::PtrReadWrite(bad), observed.cols, observed.rows,
                           static_cast<int>(pixels.step), paths, static_cast<int>(count));
            std::size_t threads = count * paths;
            if (!operation.run(1, &threads, nullptr, true))
                return std::nullopt;
            cv::Mat mask(static_cast<int>(count), 1, CV_32S, rejected.data() + first);
            bad.copyTo(mask);
        }
        return rejected;
    } catch (const cv::Exception&) {
        return std::nullopt;
    }
}

double median(std::vector<double>& values) {
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    return values.size() % 2 ? *middle : (*middle + *std::max_element(values.begin(), middle)) * .5;
}

std::vector<cv::Mat> make_cepstra(const cv::Mat& observed, int maximum_shift, double fraction = .63,
                                 double relative_floor = .08, double absolute_floor = .001) {
    const int edge = std::min(observed.cols, observed.rows);
    if (edge < 5)
        return {};
    const int side = std::min(edge, std::max(2 * maximum_shift + 8, static_cast<int>(std::lround(fraction * edge))));
    cv::Mat floats, gray;
    observed.convertTo(floats, CV_32F);
    cv::transform(floats, gray, cv::Matx13f(.114f, .587f, .299f));
    std::vector<double> hann(side);
    for (int i = 0; i < side; ++i)
        hann[i] = .5 - .5 * std::cos((2 * CV_PI * i) / (side - 1));
    cv::Mat window(side, side, CV_64F);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            window.at<double>(y, x) = hann[y] * hann[x];
    const double weight = cv::sum(window)[0];

    std::vector<cv::Mat> result;
    const int right = gray.cols - side;
    const int bottom = gray.rows - side;
    std::vector<double> powers(window.total());
    for (const int y : {0, bottom / 2, bottom}) {
        for (const int x : {0, right / 2, right}) {
            cv::Mat values;
            gray(cv::Rect(x, y, side, side)).convertTo(values, CV_64F);
            const double mean = cv::sum(values.mul(window))[0] / weight;
            const cv::Mat centered = (values - mean);
            const cv::Mat signal = centered.mul(window);
            if (cv::norm(signal, cv::NORM_L2SQR) / static_cast<double>(window.total()) < 4.)
                continue;
            cv::Mat spectrum;
            cv::dft(signal, spectrum, cv::DFT_COMPLEX_OUTPUT);
            auto* bins = spectrum.ptr<cv::Vec2d>();
            for (std::size_t i = 0; i < powers.size(); ++i)
                powers[i] = bins[i].dot(bins[i]);
            const double floor = relative_floor * median(powers) + absolute_floor;
            for (std::size_t i = 0; i < powers.size(); ++i)
                bins[i] = {std::log(bins[i].dot(bins[i]) + floor), 0.};
            cv::Mat cepstrum;
            cv::idft(spectrum, cepstrum, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
            result.push_back(std::move(cepstrum));
        }
    }
    return result;
}

double displacement_evidence(const std::vector<cv::Mat>& cepstra, cv::Point d) {
    if (cepstra.empty())
        return 0.;
    std::array<std::vector<double>, 4> scores;
    for (const auto& cepstrum : cepstra) {
        const auto value = [&](cv::Point point) {
            const auto wrap = [&](int v) { return (v % cepstrum.rows + cepstrum.rows) % cepstrum.rows; };
            return cepstrum.at<double>(wrap(point.y), wrap(point.x));
        };
        const double peak = value(d);
        std::vector<double> adjacent, rotated;
        for (const auto q : {cv::Point{0, 1}, cv::Point{0, -1}, cv::Point{1, 0}, cv::Point{-1, 0}})
            if (d + q != cv::Point{})
                adjacent.push_back(value(d + q));
        for (const auto q : {cv::Point{d.x, -d.y}, cv::Point{d.y, d.x}, cv::Point{-d.y, d.x},
                             cv::Point{-d.x, d.y}, cv::Point{d.y, -d.x}, cv::Point{-d.y, -d.x}})
            if (q != d && q != -d)
                rotated.push_back(value(q));
        const double local = peak - median(adjacent);
        scores[0].push_back(peak);
        scores[1].push_back(local);
        scores[2].push_back(rotated.empty() ? local : peak - median(rotated));
        scores[3].push_back(-.5 * value(2 * d));
    }
    return .28 * median(scores[0]) + .62 * median(scores[1]) + .24 * median(scores[2]) + .26 * median(scores[3]);
}

double box_evidence(const std::vector<cv::Mat>& cepstra, cv::Point step, int samples) {
    std::vector<double> scores;
    for (const auto& view : cepstra) {
        if (2 * samples * std::max(step.x, std::abs(step.y)) + 1 >= view.rows / 2)
            continue;
        const auto value = [&](cv::Point p) {
            const auto wrap = [&](int v) { return v < 0 ? v + view.rows : v; };
            return view.at<double>(wrap(p.y), wrap(p.x));
        };
        const auto contrast = [&](cv::Point p) {
            double neighbors = 0.;
            int count = 0;
            for (const auto delta : {cv::Point{1, 0}, cv::Point{-1, 0}, cv::Point{0, 1}, cv::Point{0, -1}}) {
                if (p + delta != cv::Point{}) {
                    neighbors += value(p + delta);
                    ++count;
                }
            }
            return value(p) - .65 * neighbors / count;
        };
        scores.push_back(-contrast(samples * step) - .35 * contrast(2 * samples * step)
                         + .175 * (contrast((samples - 1) * step) + contrast((samples + 1) * step))
                         + .12 * contrast(step));
    }
    return scores.empty() ? -1. : median(scores);
}

} // namespace

TwoTapSearch rank_two_tap_shifts(const cv::Mat& observed, int maximum_shift, TwoTapWeights weights) {
    if (observed.empty() || observed.type() != CV_8UC3 || maximum_shift < 1 || maximum_shift > 64)
        throw std::invalid_argument("Expected an RGB8 observation and a two-tap search extent from 1 to 64");
    tap_detail::validate(weights);
    cv::Scalar mean, deviation;
    cv::meanStdDev(observed, mean, deviation);
    const bool flat = deviation == cv::Scalar{};
    const int xmax = std::min(maximum_shift, observed.cols);
    const int ymax = std::min(maximum_shift, observed.rows);
    std::vector<cv::Point> offsets;
    for (int x = 0; x <= xmax; ++x)
        for (int y = x == 0 ? 1 : -ymax; y <= ymax; ++y)
            offsets.emplace_back(x, y);
    const auto start = std::chrono::steady_clock::now();
    const auto rejected = flat ? std::nullopt : scan_opencl(observed, offsets, weights);
    TwoTapSearch result;
    result.used_opencl = rejected.has_value();
    auto& matches = result.offsets;
    for (std::size_t i = 0; i < offsets.size(); ++i)
        if (flat || (rejected ? (*rejected)[i] == 0 : feasible_shift(observed, offsets[i], weights)))
            matches.push_back({offsets[i], 0.});
    result.feasibility_milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (matches.size() < 2)
        return result;
    const auto cepstra = flat ? std::vector<cv::Mat>{} : make_cepstra(observed, maximum_shift);
    for (auto& match : matches)
        match.spectral_evidence = displacement_evidence(cepstra, match.offset);
    const auto key = [](const auto& x) {
        return std::tuple{-x.spectral_evidence, x.offset.dot(x.offset), x.offset.x, x.offset.y};
    };
    std::sort(matches.begin(), matches.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
    return result;
}

std::vector<BoxMotionHypothesis> rank_box_motion(const cv::Mat& observed, int maximum_step, int maximum_samples,
                                               int capture_error_limit) {
    if (observed.empty() || observed.type() != CV_8UC3 || maximum_step < 1 || maximum_step > 6 ||
        maximum_samples < 3 || maximum_samples > 16 || capture_error_limit < 0 || capture_error_limit > 255)
        throw std::invalid_argument("Expected an RGB8 observation, step up to 6 and exposure length from 3 to 16");
    const auto cepstra = std::min(observed.cols, observed.rows) >= 72 ?
        make_cepstra(observed, 0, .65, .05, .05) : std::vector<cv::Mat>{};
    std::vector<BoxMotionHypothesis> hypotheses;
    for (int x = 0; x <= maximum_step; ++x) {
        for (int y = x == 0 ? 1 : -maximum_step; y <= maximum_step; ++y) {
            const auto step = cv::Point(x, y);
            const cv::Size overlap(observed.cols - x, observed.rows - std::abs(y));
            if (overlap.empty())
                continue;
            const cv::Rect first(cv::Point(0, std::max(0, -y)), overlap);
            const int largest_jump = static_cast<int>(cv::norm(observed(first), observed(first + step), cv::NORM_INF));
            for (int samples = 3; samples <= maximum_samples; ++samples) {
                if ((samples - 1) * x <= observed.cols && (samples - 1) * std::abs(y) <= observed.rows &&
                    samples * largest_jump <= 255 + samples - 1 + 2 * samples * capture_error_limit)
                    hypotheses.push_back({step, samples, box_evidence(cepstra, step, samples)});
            }
        }
    }
    const auto rank = [](const auto& h) {
        return std::tuple{-h.spectral_evidence, h.samples, h.step.dot(h.step), h.step.x, h.step.y};
    };
    std::sort(hypotheses.begin(), hypotheses.end(), [&](const auto& a, const auto& b) { return rank(a) < rank(b); });
    return hypotheses;
}

} // namespace portrait_selection
