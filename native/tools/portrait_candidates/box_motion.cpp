#include "box_motion.h"

#include <opencv2/core/ocl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <queue>
#include <stdexcept>
#include <vector>

namespace portrait_selection {
namespace {

constexpr int maximum_samples = 16;

struct Camera {
    cv::Point step;
    int samples;
    cv::Rect sensor;
    cv::Size clear_size;

    Camera(cv::Size size, cv::Point direction, int count) : samples(count) {
        if (size.empty() || direction == cv::Point{} || samples < 2 || samples > maximum_samples)
            throw std::invalid_argument("Expected a nonzero motion step and 2 to 16 exposure samples");
        const auto dx = static_cast<std::int64_t>(direction.x) * (samples - 1);
        const auto dy = static_cast<std::int64_t>(direction.y) * (samples - 1);
        const auto width = std::abs(dx), height = std::abs(dy);
        if (width > size.width || height > size.height ||
            size.width + width > std::numeric_limits<int>::max() ||
            size.height + height > std::numeric_limits<int>::max())
            throw std::invalid_argument("Motion span exceeds the sensor dimensions");
        step = direction.x < 0 || (direction.x == 0 && direction.y < 0) ? -direction : direction;
        sensor = cv::Rect(0, step.y < 0 ? static_cast<int>(height) : 0, size.width, size.height);
        clear_size = {size.width + static_cast<int>(width), size.height + static_cast<int>(height)};
    }
};

cv::Mat inverse_response_opencl(cv::Size size, const Camera& camera) {
    try {
        const auto area = static_cast<std::int64_t>(size.width) * size.height;
        if (area < 16384 || area > std::numeric_limits<int>::max() || !cv::ocl::useOpenCL() ||
            !(cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU))
            return {};
        static const cv::ocl::ProgramSource program("portrait", "box_motion_response", R"CLC(
            __kernel void inverse_weights(__global float2* target, int width, int height, int dx, int dy, int count) {
                const int x = get_global_id(0), y = get_global_id(1);
                if (x >= width || y >= height)
                    return;
                const float fx = (float)(x <= width / 2 ? x : x - width) / width;
                const float fy = (float)(y <= height / 2 ? y : y - height) / height;
                const float pi = 3.14159265359f;
                const float cycles = fx * dx + fy * dy;
                const float half_phase = pi * (cycles - rint(cycles));
                const float amplitude = fabs(half_phase) < 1e-12f ? 1.f :
                    sin(count * half_phase) / (count * sin(half_phase));
                const float center = (count - 1) * half_phase;
                const float fallback = (count - 1) * pi * cycles;
                const float penalty = .025f * (1.f + 4.f * (fx * fx + fy * fy));
                float cosine, fallback_cosine;
                const float sine = sincos(center, &cosine), fallback_sine = sincos(fallback, &fallback_cosine);
                target[x + y * width] = (float2)(amplitude * cosine + penalty * fallback_cosine,
                    -amplitude * sine - penalty * fallback_sine) / (amplitude * amplitude + penalty);
            }
        )CLC", "");
        cv::ocl::Kernel kernel("inverse_weights", program);
        if (kernel.empty())
            return {};
        cv::UMat weights(size, CV_32FC2);
        kernel.args(cv::ocl::KernelArg::PtrWriteOnly(weights), size.width, size.height,
                    camera.step.x, camera.step.y, camera.samples);
        std::size_t work[]{static_cast<std::size_t>(size.width), static_cast<std::size_t>(size.height)};
        if (!kernel.run(2, work, nullptr, true))
            return {};
        cv::Mat result;
        weights.copyTo(result);
        return result;
    } catch (const cv::Exception&) {
        return {};
    }
}

cv::Mat inverse_response_cpu(cv::Size size, const Camera& camera) {
    const int width = size.width, height = size.height;
    cv::Mat inverse(size, CV_32FC2);
    for (int y = 0; y < height; ++y) {
        const double fy = static_cast<double>(y <= height / 2 ? y : y - height) / height;
        auto* row = inverse.ptr<cv::Vec2f>(y);
        for (int x = 0; x < width; ++x) {
            const double fx = static_cast<double>(x <= width / 2 ? x : x - width) / width;
            const double cycles = fx * camera.step.x + fy * camera.step.y;
            const double half = std::numbers::pi * std::remainder(cycles, 1.);
            const double amplitude = std::abs(half) < 1e-12 ? 1. :
                std::sin(camera.samples * half) / (camera.samples * std::sin(half));
            const double center = (camera.samples - 1) * half;
            const double fallback_center = (camera.samples - 1) * std::numbers::pi * cycles;
            const double penalty = .025 * (1. + 4. * (fx * fx + fy * fy));
            const double denominator = amplitude * amplitude + penalty;
            row[x] = {static_cast<float>((std::cos(center) * amplitude + penalty * std::cos(fallback_center)) /
                                        denominator),
                      static_cast<float>((-std::sin(center) * amplitude - penalty * std::sin(fallback_center)) /
                                        denominator)};
        }
    }
    return inverse;
}

cv::Mat spectral_guide(const cv::Mat& observed, const Camera& camera, bool& used_opencl) {
    const int across = camera.clear_size.width - observed.cols;
    const int down = camera.clear_size.height - observed.rows;
    const int border = std::max({20, across, down});
    const auto padded_size = [border](int size) {
        if (size + 2LL * border > std::numeric_limits<int>::max())
            throw std::invalid_argument("Motion guide is too large");
        const int result = cv::getOptimalDFTSize(size + 2 * border);
        if (result < 0)
            throw std::invalid_argument("Motion guide is too large");
        return result;
    };
    const int height = padded_size(camera.clear_size.height);
    const int width = padded_size(camera.clear_size.width);
    cv::Mat padded;
    cv::copyMakeBorder(observed, padded, border + camera.sensor.y,
                       height - observed.rows - border - camera.sensor.y,
                       border, width - observed.cols - border, cv::BORDER_REFLECT_101);
    auto inverse = inverse_response_opencl(padded.size(), camera);
    used_opencl = !inverse.empty();
    if (!used_opencl)
        inverse = inverse_response_cpu(padded.size(), camera);
    const cv::Rect crop(border, border, camera.clear_size.width, camera.clear_size.height);
    std::vector<cv::Mat> channels;
    cv::split(padded, channels);
    for (auto& channel : channels) {
        cv::Mat spectrum;
        channel.convertTo(channel, CV_32F);
        cv::dft(channel, spectrum, cv::DFT_COMPLEX_OUTPUT);
        cv::mulSpectrums(spectrum, inverse, spectrum, 0);
        cv::idft(spectrum, channel, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
        channel(crop).convertTo(channel, CV_8U);
    }
    cv::Mat result;
    cv::merge(channels, result);
    return result;
}

struct Interval {
    int low = 0;
    int high = 0;
};

void set_path_limits(std::vector<Interval>& limits, const std::vector<cv::Point>& points, int channel,
                     const BoxMotionOptions& options) {
    if (!options.guide_error_limit)
        return;
    limits.resize(points.size());
    const int radius = *options.guide_error_limit;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto p = points[i];
        if (!options.guide_mask.empty() && options.guide_mask.at<std::uint8_t>(p) == 0) {
            limits[i] = {0, 255};
        } else {
            const int wanted = options.guide.at<cv::Vec3b>(p)[channel];
            limits[i] = {std::max(0, wanted - radius), std::min(255, wanted + radius)};
        }
    }
}

template <typename Callback>
bool visit_paths(const cv::Mat& observed, const Camera& camera, Callback visit) {
    std::vector<cv::Point> points;
    std::vector<int> readings;
    const auto origin = camera.sensor.tl();
    for (int y = camera.sensor.y; y < camera.sensor.br().y; ++y) {
        for (int x = 0; x < observed.cols; ++x) {
            const cv::Point start(x, y);
            if (camera.sensor.contains(start - camera.step))
                continue;
            points.clear();
            auto at = start;
            for (; camera.sensor.contains(at); at += camera.step)
                points.push_back(at);
            readings.resize(points.size());
            for (int i = 1; i < camera.samples; ++i, at += camera.step)
                points.push_back(at);
            for (int c = 0; c < 3; ++c) {
                for (std::size_t i = 0; i < readings.size(); ++i)
                    readings[i] = observed.at<cv::Vec3b>(points[i] - origin)[c];
                if (!visit(points, c, readings))
                    return false;
            }
        }
    }
    return true;
}

class PathSolver {
public:
    explicit PathSolver(int width) : width_(width) {}

    void set_readings(const std::vector<int>& readings, int replay_radius) {
        windows_.resize(readings.size());
        for (std::size_t i = 0; i < readings.size(); ++i) {
            const int low = std::max(0, readings[i] - replay_radius);
            const int high = std::min(255, readings[i] + replay_radius);
            windows_[i] = {width_ * low - width_ / 2, width_ * high + (width_ - 1) / 2};
        }
        const auto length = readings.size() + width_ - 1;
        pixels_.resize(length);
        prefix_.resize(length + 1);
        bounds_.resize(prefix_.size());
    }

    void set_guide(const std::vector<int>& guide) {
        wanted_ = guide;
        guide_prefix_.resize(wanted_.size() + 1);
        for (std::size_t i = 0; i < wanted_.size(); ++i)
            guide_prefix_[i + 1] = guide_prefix_[i] + wanted_[i];
    }

    bool allows_replay(const std::vector<Interval>& limits) {
        if (limits.empty())
            std::fill(pixels_.begin(), pixels_.end(), Interval{0, 255});
        else
            std::copy(limits.begin(), limits.end(), pixels_.begin());
        for (std::size_t i = 1; i < windows_.size(); ++i) {
            if (windows_[i].low > windows_[i - 1].high + 255 || windows_[i - 1].low > windows_[i].high + 255)
                return false;
        }
        return feasible();
    }

    int solve(std::vector<int>& result, bool refine_guide, const std::vector<Interval>& limits) {
        int unavoidable = 0;
        for (std::size_t i = 0; i < windows_.size(); ++i) {
            if (i > 0 && (windows_[i].low > windows_[i - 1].high + 255 ||
                          windows_[i - 1].low > windows_[i].high + 255))
                return -1;
            const auto sum = static_cast<int>(guide_prefix_[i + width_] - guide_prefix_[i]);
            const int miss = std::max({0, windows_[i].low - sum, sum - windows_[i].high});
            unavoidable = std::max(unavoidable, (miss + width_ - 1) / width_);
        }
        if (unavoidable == 0) {
            result = wanted_;
            return 0;
        }
        int low = unavoidable - 1;
        int high = unavoidable;
        while (!fits_guide(high, limits)) {
            if (high == 255)
                return -1;
            low = high;
            high = std::min(high * 2, 255);
        }
        while (high > low + 1) {
            const int mid = (high + low) / 2;
            if (fits_guide(mid, limits))
                high = mid;
            else
                low = mid;
        }
        if (!fits_guide(high, limits))
            throw std::logic_error("The exact motion projection lost a feasible path");
        back_substitute();
        result.resize(wanted_.size());
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = static_cast<int>(prefix_[i + 1] - prefix_[i]);
        balance_residues(result);
        if (refine_guide)
            refine_slack(result);
        return high;
    }

private:
    static constexpr int infinity = 1'000'000;

    int& bound(std::size_t from, std::size_t to) {
        return bounds_[from][maximum_samples + to - from];
    }

    bool fits_guide(int radius, const std::vector<Interval>& limits) {
        for (std::size_t i = 0; i < wanted_.size(); ++i) {
            pixels_[i] = {std::max(0, wanted_[i] - radius), std::min(255, wanted_[i] + radius)};
            if (!limits.empty()) {
                pixels_[i].low = std::max(pixels_[i].low, limits[i].low);
                pixels_[i].high = std::min(pixels_[i].high, limits[i].high);
            }
        }
        return feasible();
    }

    bool feasible() {
        const auto width = static_cast<std::size_t>(width_);
        for (auto& row : bounds_)
            row.fill(infinity);
        for (std::size_t i = 0; i < pixels_.size(); ++i) {
            bound(i, i + 1) = pixels_[i].high;
            bound(i + 1, i) = -pixels_[i].low;
        }
        for (std::size_t i = 0; i < windows_.size(); ++i) {
            bound(i, i + width) = windows_[i].high;
            bound(i + width, i) = -windows_[i].low;
        }
        // Eliminating a prefix sum connects only its next width neighbors.
        // An upper and lower bound conflict exactly when they give a negative cycle.
        for (std::size_t at = 0; at < prefix_.size(); ++at) {
            const auto end = std::min(at + width + 1, prefix_.size());
            for (auto from = at + 1; from < end; ++from) {
                const int incoming = bound(from, at);
                if (incoming == infinity)
                    continue;
                if (bound(at, from) != infinity && incoming + bound(at, from) < 0)
                    return false;
                for (auto to = at + 1; to < end; ++to) {
                    const int outgoing = bound(at, to);
                    if (from != to && outgoing != infinity) {
                        auto& score = bound(from, to);
                        score = std::min(score, incoming + outgoing);
                    }
                }
            }
        }
        return true;
    }

    void back_substitute() {
        const auto width = static_cast<std::size_t>(width_);
        for (std::size_t i = prefix_.size(); i-- > 0;) {
            auto low = std::numeric_limits<std::int64_t>::min();
            auto high = std::numeric_limits<std::int64_t>::max();
            const auto end = std::min(i + width + 1, prefix_.size());
            for (auto j = i + 1; j < end; ++j) {
                if (const int incoming = bound(j, i); incoming != infinity)
                    high = std::min(high, prefix_[j] + incoming);
                if (const int outgoing = bound(i, j); outgoing != infinity)
                    low = std::max(low, prefix_[j] - outgoing);
            }
            if (low > high)
                throw std::logic_error("Inconsistent motion prefix bounds");
            prefix_[i] = std::clamp(guide_prefix_[i], low, high);
        }
    }

    // A constant change for each residue modulo the window width keeps every sum
    // when the changes add to zero. Optimize this integer freedom at fixed sums.
    void balance_residues(std::vector<int>& solution) const {
        struct Residue {
            Interval allowed{-255, 255};
            std::int64_t count = 0;
            std::int64_t wanted_delta = 0;
            int delta = 0;
        };
        const auto width = static_cast<std::size_t>(width_);
        std::vector<Residue> groups(width);
        for (std::size_t i = 0; i < solution.size(); ++i) {
            auto& group = groups[i % width];
            ++group.count;
            group.wanted_delta += wanted_[i] - solution[i];
            group.allowed.low = std::max(group.allowed.low, pixels_[i].low - solution[i]);
            group.allowed.high = std::min(group.allowed.high, pixels_[i].high - solution[i]);
        }
        int drift = 0;
        for (auto& group : groups) {
            const int least_error = static_cast<int>(std::lround(static_cast<double>(group.wanted_delta) / group.count));
            group.delta = std::clamp(least_error, group.allowed.low, group.allowed.high);
            drift += group.delta;
        }
        if (drift != 0) {
            const int direction = drift > 0 ? -1 : 1;
            using Cost = std::pair<std::int64_t, std::size_t>;
            std::priority_queue<Cost, std::vector<Cost>, std::greater<Cost>> available;
            const auto offer = [&](std::size_t i) {
                const auto& group = groups[i];
                const int next = group.delta + direction;
                if (next >= group.allowed.low && next <= group.allowed.high) {
                    const auto cost = group.count * (2 * group.delta * direction + 1) -
                                      2 * direction * group.wanted_delta;
                    available.emplace(cost, i);
                }
            };
            for (std::size_t i = 0; i < groups.size(); ++i)
                offer(i);
            while (drift != 0) {
                if (available.empty())
                    throw std::logic_error("Could not balance the exact integer motion sums");
                const auto i = available.top().second;
                available.pop();
                groups[i].delta += direction;
                drift += direction;
                offer(i);
            }
        }
        for (std::size_t i = 0; i < solution.size(); ++i)
            solution[i] += groups[i % width].delta;
    }

    void refine_slack(std::vector<int>& solution) const {
        const auto width = static_cast<std::size_t>(width_);
        std::vector<int> sums(windows_.size());
        for (std::size_t i = 0; i < width; ++i)
            sums[0] += solution[i];
        for (std::size_t i = 1; i < sums.size(); ++i)
            sums[i] = sums[i - 1] + solution[i + width - 1] - solution[i - 1];

        // Move a single pixel, or transfer a value between adjacent pixels. The
        // transfer leaves their shared windows unchanged. Every accepted move
        // keeps the proved radii and does not increase squared distance to the guide.
        for (int pass = 0; pass < 4; ++pass) {
            bool changed = false;
            for (std::size_t j = 0; j < solution.size(); ++j) {
                const auto i = pass % 2 == 0 ? j : solution.size() - 1 - j;
                const auto first = i + 1 > width ? i + 1 - width : 0;
                const auto end = std::min(i + 1, sums.size());
                const auto permitted = [&](std::size_t k) {
                    return Interval{pixels_[k].low - solution[k], pixels_[k].high - solution[k]};
                };
                const auto constrain = [&](Interval& range, std::size_t window, int sign) {
                    const int low = windows_[window].low - sums[window];
                    const int high = windows_[window].high - sums[window];
                    range.low = std::max(range.low, sign > 0 ? low : -high);
                    range.high = std::min(range.high, sign > 0 ? high : -low);
                };
                auto range = permitted(i);
                for (auto k = first; k < end; ++k)
                    constrain(range, k, 1);
                const int change = std::clamp(wanted_[i] - solution[i], range.low, range.high);
                if (change != 0) {
                    solution[i] += change;
                    for (auto k = first; k < end; ++k)
                        sums[k] += change;
                    changed = true;
                }
                if (i + 1 == solution.size())
                    continue;
                const auto left = permitted(i), right = permitted(i + 1);
                range = {std::max(left.low, -right.high), std::min(left.high, -right.low)};
                const bool leaves_window = i + 1 >= width;
                const bool enters_window = i + 1 < sums.size();
                if (leaves_window)
                    constrain(range, i + 1 - width, 1);
                if (enters_window)
                    constrain(range, i + 1, -1);
                const int transfer = std::clamp((wanted_[i] - solution[i] - wanted_[i + 1] + solution[i + 1]) / 2,
                                                 range.low, range.high);
                if (transfer != 0) {
                    solution[i] += transfer;
                    solution[i + 1] -= transfer;
                    if (leaves_window)
                        sums[i + 1 - width] += transfer;
                    if (enters_window)
                        sums[i + 1] -= transfer;
                    changed = true;
                }
            }
            if (!changed)
                break;
        }
    }

    int width_;
    std::vector<int> wanted_;
    std::vector<Interval> windows_;
    std::vector<Interval> pixels_;
    std::vector<std::int64_t> guide_prefix_;
    std::vector<std::int64_t> prefix_;
    std::vector<std::array<int, 2 * maximum_samples + 1>> bounds_;
};

int smallest_replay_radius(const cv::Mat& observed, const Camera& camera, const BoxMotionOptions& options) {
    const int limit = options.capture_error_limit.value_or(0);
    const int width = camera.samples;
    const cv::Size overlap(observed.cols - camera.step.x, observed.rows - std::abs(camera.step.y));
    const cv::Rect first(cv::Point(0, std::max(0, -camera.step.y)), overlap);
    const int jump = overlap.empty() ? 0 :
        static_cast<int>(cv::norm(observed(first), observed(first + camera.step), cv::NORM_INF));
    const int gap = std::max(0, width * jump - (255 + width - 1));
    int radius = (gap + 2 * width - 1) / (2 * width);
    if (radius > limit)
        return -1;
    PathSolver solver(width);
    std::vector<Interval> limits;
    const bool admitted = visit_paths(observed, camera, [&](const auto& points, int c, const auto& readings) {
        set_path_limits(limits, points, c, options);
        const auto fits = [&](int error) {
            solver.set_readings(readings, error);
            return solver.allows_replay(limits);
        };
        if (fits(radius))
            return true;
        if (radius == limit || !fits(limit))
            return false;
        int low = radius, high = limit;
        while (high > low + 1) {
            const int mid = (high + low) / 2;
            if (fits(mid))
                high = mid;
            else
                low = mid;
        }
        radius = high;
        return true;
    });
    return admitted ? radius : -1;
}

} // namespace

BoxMotionResult reconstruct_box_motion(const cv::Mat& observed, cv::Point step, int samples,
                                       const BoxMotionOptions& options) {
    if (observed.type() != CV_8UC3)
        throw std::invalid_argument("Expected an RGB8 motion observation");
    const Camera camera(observed.size(), step, samples);
    const auto& guide = options.guide;
    const auto& guide_source = options.guide_observation;
    if (!guide.empty() && (guide.type() != CV_8UC3 || guide.size() != camera.clear_size))
        throw std::invalid_argument("The guide must be RGB8 and match the clear motion canvas");
    if (!guide_source.empty() && (guide_source.type() != CV_8UC3 || guide_source.size() != observed.size() ||
                                 !guide.empty()))
        throw std::invalid_argument("A guide observation must match the motion observation and cannot accompany a clear guide");
    if (options.guide_error_limit && (guide.empty() || *options.guide_error_limit < 0 ||
                                      *options.guide_error_limit > 255))
        throw std::invalid_argument("A guide error from 0 to 255 requires a clear guide");
    if (!options.guide_mask.empty()) {
        const auto& mask = options.guide_mask;
        if (!options.guide_error_limit || mask.type() != CV_8UC1 || mask.size() != camera.clear_size)
            throw std::invalid_argument("A guide mask must match the clear guide and have a guide error limit");
        cv::Mat invalid = (mask != 0) & (mask != 255);
        if (cv::countNonZero(invalid) || !cv::countNonZero(mask))
            throw std::invalid_argument("A guide mask must be binary with at least one selected pixel");
    }
    BoxMotionResult result;
    result.step = camera.step;
    result.clear_size = camera.clear_size;
    const int limit = options.capture_error_limit.value_or(0);
    if (limit < 0 || limit > 255)
        throw std::invalid_argument("Expected capture error within 0 to 255 gray levels");
    const bool certify = options.capture_error_limit || options.guide_error_limit;
    if (certify) {
        result.replay_radius = smallest_replay_radius(observed, camera, options);
        if (result.replay_radius < 0)
            return result;
    }
    result.guide = guide.empty() ? spectral_guide(guide_source.empty() ? observed : guide_source,
                                                 camera, result.used_opencl) : guide;
    result.image = result.guide.clone();
    PathSolver solver(samples);
    std::vector<int> wanted, values;
    std::vector<Interval> limits;
    const bool feasible = visit_paths(observed, camera, [&](const auto& points, int c, const auto& readings) {
        wanted.resize(points.size());
        for (std::size_t i = 0; i < points.size(); ++i)
            wanted[i] = result.guide.at<cv::Vec3b>(points[i])[c];
        solver.set_readings(readings, result.replay_radius);
        solver.set_guide(wanted);
        set_path_limits(limits, points, c, options);
        const int radius = solver.solve(values, result.replay_radius > 0, limits);
        if (radius < 0)
            return false;
        result.guide_radius = std::max(result.guide_radius, radius);
        for (std::size_t i = 0; i < points.size(); ++i)
            result.image.at<cv::Vec3b>(points[i])[c] = static_cast<std::uint8_t>(values[i]);
        return true;
    });
    if (!feasible) {
        if (certify)
            throw std::logic_error("The minimum capture error lost its feasible motion projection");
        result.image.release();
    }
    return result;
}

cv::Mat replay_box_motion(const cv::Mat& clear, cv::Size sensor, cv::Point step, int samples) {
    const Camera camera(sensor, step, samples);
    if (clear.size() != camera.clear_size || clear.type() != CV_8UC3)
        throw std::invalid_argument("Invalid clear motion raster");
    cv::Mat output(sensor, CV_8UC3);
    for (int y = 0; y < output.rows; ++y) {
        auto* row = output.ptr<cv::Vec3b>(y);
        for (int x = 0; x < output.cols; ++x) {
            cv::Vec3i total{};
            cv::Point point = cv::Point(x, y) + camera.sensor.tl();
            for (int tap = 0; tap < samples; ++tap, point += camera.step) {
                const auto value = clear.at<cv::Vec3b>(point);
                for (int c = 0; c < 3; ++c)
                    total[c] += value[c];
            }
            for (int c = 0; c < 3; ++c)
                row[x][c] = static_cast<std::uint8_t>((total[c] + samples / 2) / samples);
        }
    }
    return output;
}

} // namespace portrait_selection
