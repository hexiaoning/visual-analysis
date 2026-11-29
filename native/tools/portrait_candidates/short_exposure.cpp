#include "short_exposure.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <opencv2/core/ocl.hpp>

namespace portrait_selection {
namespace {

int ceil_divide(int numerator, int denominator) {
    return numerator / denominator + (numerator % denominator > 0);
}

int floor_divide(int numerator, int denominator) {
    return numerator / denominator - (numerator % denominator < 0);
}

void check_image(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_8UC3)
        throw std::invalid_argument("Expected a nonempty three-channel RGB8 image");
}

void check_pair(const cv::Mat& first, const cv::Mat& second) {
    check_image(first);
    check_image(second);
    if (first.size() != second.size())
        throw std::invalid_argument("Exposure image dimensions differ");
}

template<typename Change>
void keep_best_changes(std::vector<Change>& changes, std::size_t budget) {
    if (budget >= changes.size())
        return;
    const auto middle = changes.begin() + static_cast<std::ptrdiff_t>(budget);
    std::nth_element(changes.begin(), middle, changes.end(), [](const auto& a, const auto& b) {
        return a.gain == b.gain ? a.offset < b.offset : a.gain > b.gain;
    });
    changes.resize(budget);
}

struct LinearLimit {
    int slope = 0;
    int intercept = 0;

    int at(int argument) const {
        return slope * argument + intercept;
    }
};

std::array<int, 4> refine_phase_channel(const std::array<int, 4>& base,
                                        const std::array<int, 4>& proposals, int percentage) {
    // (u, v, -v, -u) holds both exposure-pair sums fixed.
    constexpr std::array<int, 4> u_factor{1, 0, 0, -1};
    constexpr std::array<int, 4> v_factor{0, 1, -1, 0};
    int u_min = std::max(-base[0], base[3] - 255);
    int u_max = std::min(255 - base[0], base[3]);
    std::array<LinearLimit, 7> lower{}, upper{};
    lower[0] = {0, std::max(-base[1], base[2] - 255)};
    upper[0] = {0, std::min(255 - base[1], base[2])};
    std::size_t lower_count = 1, upper_count = 1;

    for (std::size_t i = 0; i < base.size(); ++i) {
        for (std::size_t j = i + 1; j < base.size(); ++j) {
            if (base[i] == base[j])
                continue;
            const auto high = base[i] > base[j] ? i : j;
            const auto low = base[i] > base[j] ? j : i;
            const int gap = base[high] - base[low];
            const int margin = ceil_divide(gap * percentage, 100) - gap;
            const int a = u_factor[high] - u_factor[low];
            const int b = v_factor[high] - v_factor[low];
            // Preserve the sign and requested minimum of the original nonzero gap.
            // If |b| is two, the comparison only involves the v pair, so a is zero.
            if (b > 0)
                lower[lower_count++] = {-a / b, ceil_divide(margin, b)};
            else if (b < 0)
                upper[upper_count++] = {a / -b, floor_divide(-margin, -b)};
            else if (a > 0)
                u_min = std::max(u_min, ceil_divide(margin, a));
            else
                u_max = std::min(u_max, floor_divide(-margin, -a));
        }
    }

    // A feasible u makes each lower bound on v at most each upper bound.
    for (std::size_t i = 0; i < lower_count; ++i) {
        for (std::size_t j = 0; j < upper_count; ++j) {
            const int slope = lower[i].slope - upper[j].slope;
            const int intercept = upper[j].intercept - lower[i].intercept;
            if (slope > 0)
                u_max = std::min(u_max, floor_divide(intercept, slope));
            else if (slope < 0)
                u_min = std::max(u_min, ceil_divide(-intercept, -slope));
        }
    }

    const int target_u = (proposals[0] - base[0]) - (proposals[3] - base[3]);
    const int target_v = (proposals[1] - base[1]) - (proposals[2] - base[2]);
    const int preferred_u = floor_divide(target_u + 1, 2);
    const int preferred_v = floor_divide(target_v + 1, 2);
    const auto nearest_v = [&](int u) {
        int begin = lower[0].at(u), end = upper[0].at(u);
        for (std::size_t i = 1; i < lower_count; ++i)
            begin = std::max(begin, lower[i].at(u));
        for (std::size_t i = 1; i < upper_count; ++i)
            end = std::min(end, upper[i].at(u));
        return std::clamp(preferred_v, begin, end);
    };

    int u = std::clamp(preferred_u, u_min, u_max);
    int v = nearest_v(u);
    if (u != preferred_u || v != preferred_v) {
        // v's feasible interval has convex lower and concave upper envelopes.
        // The minimum squared error over integer v is a discrete convex function of u.
        const auto cost = [&](int x) {
            const int a = 2 * x - target_u;
            const int b = 2 * nearest_v(x) - target_v;
            return a * a + b * b;
        };
        while (u_min < u_max) {
            const int center = u_min + (u_max - u_min) / 2;
            if (cost(center) <= cost(center + 1))
                u_max = center;
            else
                u_min = center + 1;
        }
        u = u_min;
        v = nearest_v(u);
    }
    return {u, v, -v, -u};
}

constexpr std::array<std::array<int, 2>, 2> phase_pairs{{{0, 3}, {1, 2}}};

struct PhaseTransfer {
    unsigned char* first;
    unsigned char* second;
    std::size_t offset;
    int low;
    int high;
    int target;

    int at_marginal(int marginal) const {
        return std::clamp(floor_divide(target + marginal + 1, 2), low, high);
    }
};

void balance_phase_transfers(const std::vector<PhaseTransfer>& transfers, std::vector<unsigned char>& changed) {
    const auto transfer_sum = [&](int marginal) {
        int sum = 0;
        for (const auto& transfer : transfers)
            sum += transfer.at_marginal(marginal);
        return sum;
    };
    int marginal = 0;
    int excess = transfer_sum(0);
    if (excess != 0) {
        int low = excess < 0 ? 1 : -1024;
        int high = excess < 0 ? 1024 : 0;
        // Each unit of transfer has an increasing marginal cost. Select the lowest
        // costs until the transfers sum to zero. The common solution is feasible.
        while (low < high) {
            const int middle = low + (high - low) / 2;
            if (transfer_sum(middle) >= 0)
                high = middle;
            else
                low = middle + 1;
        }
        marginal = low;
        excess = transfer_sum(marginal);
    }
    for (const auto& transfer : transfers) {
        int delta = transfer.at_marginal(marginal);
        if (excess > 0 && delta > transfer.low && 2 * delta - 1 - transfer.target == marginal) {
            --delta;
            --excess;
        }
        *transfer.first = static_cast<unsigned char>(*transfer.first + delta);
        *transfer.second = static_cast<unsigned char>(*transfer.second - delta);
        if (delta != 0)
            changed[transfer.offset] = 1;
    }
}

std::size_t refine_phase_block_means(std::array<cv::Mat, 4>& frames, const std::array<cv::Mat, 4>& proposals,
                                    const cv::Mat& valid, int side) {
    const auto area = static_cast<std::size_t>(side) * side;
    std::vector<PhaseTransfer> transfers;
    transfers.reserve(area);
    std::vector<unsigned char> changed(area);
    std::size_t channels = 0;
    for (int top = 0; top < valid.rows; top += side) {
        const int height = std::min(side, valid.rows - top);
        for (int left = 0; left < valid.cols; left += side) {
            const int width = std::min(side, valid.cols - left);
            for (int channel = 0; channel < 3; ++channel) {
                std::fill(changed.begin(), changed.end(), 0);
                for (const auto& pair : phase_pairs) {
                    const auto [i, j] = pair;
                    transfers.clear();
                    for (int y = top; y < top + height; ++y) {
                        auto* first = frames[i].ptr<cv::Vec3b>(y);
                        auto* second = frames[j].ptr<cv::Vec3b>(y);
                        const auto* want_first = proposals[i].ptr<cv::Vec3b>(y);
                        const auto* want_second = proposals[j].ptr<cv::Vec3b>(y);
                        const auto* support = valid.ptr<unsigned char>(y);
                        for (int x = left; x < left + width; ++x) {
                            if (support[x] == 0)
                                continue;
                            const int a = first[x][channel], b = second[x][channel];
                            const int target = (want_first[x][channel] - a) - (want_second[x][channel] - b);
                            const auto offset = static_cast<std::size_t>(y - top) * side + x - left;
                            transfers.push_back({&first[x][channel], &second[x][channel], offset,
                                                 std::max(-a, b - 255), std::min(255 - a, b), target});
                        }
                    }
                    balance_phase_transfers(transfers, changed);
                }
                channels += std::count(changed.begin(), changed.end(), 1);
            }
        }
    }
    return channels;
}

struct ChannelPair {
    int first;
    int second;

    int squared_distance(int x, int y) const {
        return (x - first) * (x - first) + (y - second) * (y - second);
    }
};

ChannelPair nearest_pair(int first, int second, int low, int high) {
    const int original_sum = first + second;
    if (original_sum >= low && original_sum <= high)
        return {first, second};
    const int sum = std::clamp(original_sum, low, high);
    const int ideal_twice = sum + first - second;
    // Both roundings are optimal on a tie. Prefer preserving the brighter proposal's order.
    const int x = std::clamp((ideal_twice + (first > second)) / 2, std::max(0, sum - 255), std::min(255, sum));
    return {x, sum - x};
}

std::optional<ShortExposurePairProjection> project_pair_on_gpu(const cv::Mat& observed, const cv::Mat& first,
                                                              const cv::Mat& second, const cv::Mat& bounds,
                                                              const cv::Mat& companion_lookup) {
    // Small inputs avoid the OpenCL initialization and transfer cost.
    if (observed.total() < 256 * 256 || observed.total() > std::numeric_limits<int>::max() / 9 ||
        !cv::ocl::useOpenCL() ||
        !(cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU))
        return std::nullopt;
    static const cv::ocl::ProgramSource program("portrait", "paired_exposure", R"CLC(
        __kernel void project_pair(__global const uchar* observed, int os, int oo,
                                   __global const uchar* first, int fs, int fo,
                                   __global const uchar* second, int ss, int so,
                                   __global const uchar* bounds, int bs, int bo,
                                   __global const uchar* lookup, int ls, int lo,
                                   __global uchar* result, int rs, int ro,
                                   int width, int height) {
            const int x = get_global_id(0), y = get_global_id(1);
            if (x >= width || y >= height) return;
            const int level = observed[oo + y * os + x];
            const int a = first[fo + y * fs + x], b = second[so + y * ss + x];
            __global const ushort* interval = (__global const ushort*)(bounds + bo + level * bs);
            const int sum = clamp(a + b, (int)interval[0], (int)interval[1]);
            const int left = clamp((sum + a - b + (a > b)) / 2, max(0, sum - 255), min(255, sum));
            result[ro + y * rs + x] = left;
            result[ro + (y + height) * rs + x] = sum - left;
            result[ro + (y + 2 * height) * rs + x] = lookup[lo + level * ls + sum];
        }
    )CLC", "");
    try {
        cv::ocl::Kernel kernel("project_pair", program);
        if (kernel.empty())
            return std::nullopt;
        const auto size = observed.size();
        cv::UMat combined(size.height * 3, size.width, CV_8UC3);
        using Arg = cv::ocl::KernelArg;
        std::size_t range[] = {static_cast<std::size_t>(size.width) * 3, static_cast<std::size_t>(size.height)};
        // Keep the OpenCL-backed buffers alive through dispatch and readback.
        const auto src = observed.getUMat(cv::ACCESS_READ);
        const auto src_a = first.getUMat(cv::ACCESS_READ);
        const auto src_b = second.getUMat(cv::ACCESS_READ);
        const auto limits = bounds.getUMat(cv::ACCESS_READ);
        const auto lookup = companion_lookup.getUMat(cv::ACCESS_READ);
        if (!kernel.args(Arg::ReadOnlyNoSize(src), Arg::ReadOnlyNoSize(src_a), Arg::ReadOnlyNoSize(src_b),
                         Arg::ReadOnlyNoSize(limits), Arg::ReadOnlyNoSize(lookup), Arg::WriteOnlyNoSize(combined),
                         size.width * 3, size.height)
                 .run(2, range, nullptr, true))
            return std::nullopt;
        cv::Mat host;
        combined.copyTo(host);
        return ShortExposurePairProjection{host.rowRange(0, size.height), host.rowRange(size.height, size.height * 2),
                                           host.rowRange(size.height * 2, size.height * 3), true};
    } catch (const cv::Exception&) {
        return std::nullopt;
    }
}

} // namespace

ShortExposureCamera::ShortExposureCamera(int short_weight, int long_weight, int companion_tolerance)
    : ShortExposureCamera(short_weight, long_weight, companion_tolerance, 1) {}

ShortExposureCamera::ShortExposureCamera(int short_weight, int long_weight, int companion_tolerance, int short_frames)
    : short_weight_(short_weight), long_weight_(long_weight) {
    if (short_weight < 1 || short_weight > max_weight || long_weight < 1 || long_weight > max_weight ||
        companion_tolerance < 0 || companion_tolerance > 255)
        throw std::invalid_argument("Exposure weights or companion tolerance are out of range");
    total_weight_ = short_frames * short_weight + long_weight;
    for (int level = 0; level <= 255; ++level) {
        const Interval sum{
            std::max(0, ceil_divide((2 * level - 1) * total_weight_, 2)),
            std::min(255 * total_weight_, ceil_divide((2 * level + 1) * total_weight_, 2) - 1)};
        const Interval allowed_long{std::max(0, level - companion_tolerance),
                                    std::min(255, level + companion_tolerance)};
        sums_[level] = sum;
        long_values_[level] = allowed_long;
    }
}

int ShortExposureCamera::render_level(int short_pixel, int long_pixel) const {
    const int sum = short_weight_ * short_pixel + long_weight_ * long_pixel;
    return (2 * sum + total_weight_) / (2 * total_weight_);
}

ShortExposureCamera::Levels ShortExposureCamera::short_values(int capture_tolerance, int maximum_sum) const {
    if (capture_tolerance < 0 || capture_tolerance > 255)
        throw std::invalid_argument("Capture tolerance must be between 0 and 255");
    Levels values{};
    for (int level = 0; level <= 255; ++level) {
        // Adjacent quantization bins share a boundary. Integer sums spanning any
        // interior bin contain at least long_weight_ consecutive values.
        const int first = sums_[std::max(0, level - capture_tolerance)].low;
        const int last = sums_[std::min(255, level + capture_tolerance)].high;
        const auto companion = long_values_[level];
        values[level] = {
            std::max(0, ceil_divide(first - long_weight_ * companion.high, short_weight_)),
            std::min(maximum_sum, floor_divide(last - long_weight_ * companion.low, short_weight_))};
    }
    return values;
}

ShortExposureBounds ShortExposureCamera::bounds(const cv::Mat& observed, int capture_tolerance) const {
    check_image(observed);
    const auto short_bounds = short_values(capture_tolerance, 255);
    cv::Mat low(observed.size(), CV_8UC3), high(observed.size(), CV_8UC3);
    for (int y = 0; y < observed.rows; ++y) {
        const auto* source = observed.ptr<unsigned char>(y);
        auto* lower = low.ptr<unsigned char>(y);
        auto* upper = high.ptr<unsigned char>(y);
        for (size_t i = 0; i < size_t(observed.cols) * 3; ++i) {
            const auto limits = short_bounds[source[i]];
            lower[i] = static_cast<unsigned char>(limits.low);
            upper[i] = static_cast<unsigned char>(limits.high);
        }
    }
    return {std::move(low), std::move(high)};
}

int ShortExposureCamera::closest_companion(int observed, int short_sum) const {
    const auto allowed = long_values_[observed];
    // Increasing the companion moves the observation by at most one level.
    const int closest = std::clamp(observed, render_level(short_sum, allowed.low),
                                   render_level(short_sum, allowed.high));
    const auto sum = sums_[closest];
    const auto contribution = short_weight_ * short_sum;
    const int low = std::max(allowed.low, ceil_divide(sum.low - contribution, long_weight_));
    const int high = std::min(allowed.high, floor_divide(sum.high - contribution, long_weight_));
    return std::clamp(observed, low, high);
}

cv::Mat ShortExposureCamera::companion(const cv::Mat& observed, const cv::Mat& short_frame) const {
    check_pair(observed, short_frame);
    cv::Mat long_frame(observed.size(), CV_8UC3);
    for (int y = 0; y < observed.rows; ++y) {
        const auto* source = observed.ptr<unsigned char>(y);
        const auto* known = short_frame.ptr<unsigned char>(y);
        auto* output = long_frame.ptr<unsigned char>(y);
        for (size_t i = 0; i < size_t(observed.cols) * 3; ++i)
            output[i] = static_cast<unsigned char>(closest_companion(source[i], known[i]));
    }
    return long_frame;
}

ShortExposurePair::ShortExposurePair(int short_weight, int long_weight, int companion_tolerance)
    : camera_(short_weight, long_weight, companion_tolerance, 2), companion_by_sum_(256, 511, CV_8U) {
    // Each pair in a batch uses the same observed-gray and short-sum lookup.
    for (int observed = 0; observed <= 255; ++observed) {
        auto* level = companion_by_sum_.ptr<unsigned char>(observed);
        for (int sum = 0; sum <= 510; ++sum)
            level[sum] = static_cast<unsigned char>(camera_.closest_companion(observed, sum));
    }
}

ShortExposurePairProjection ShortExposurePair::project(const cv::Mat& observed, const cv::Mat& first,
                                                       const cv::Mat& second, int capture_tolerance,
                                                       std::size_t channel_budget) const {
    check_pair(observed, first);
    check_pair(observed, second);
    const auto exact = camera_.short_values(0, 510);
    const auto allowed = camera_.short_values(capture_tolerance, 510);
    const bool relative_error = channel_budget != 0 && capture_tolerance != 0;
    if (!relative_error && observed.total() >= 256 * 256) {
        cv::Mat ranges(256, 1, CV_16UC2);
        for (int value = 0; value <= 255; ++value) {
            ranges.at<cv::Vec2w>(value) = {static_cast<unsigned short>(exact[value].low),
                                         static_cast<unsigned short>(exact[value].high)};
        }
        if (auto projected = project_pair_on_gpu(observed, first, second, ranges, companion_by_sum_))
            return std::move(*projected);
    }
    struct Improvement { std::size_t offset; int gain; ChannelPair values; };
    std::vector<Improvement> improvements;
    ShortExposurePairProjection result{cv::Mat(observed.size(), CV_8UC3), cv::Mat(observed.size(), CV_8UC3),
                                       cv::Mat(observed.size(), CV_8UC3)};
    const auto width = static_cast<std::size_t>(observed.cols) * 3;
    for (int y = 0; y < observed.rows; ++y) {
        const auto* source = observed.ptr<unsigned char>(y);
        const auto* left = first.ptr<unsigned char>(y);
        const auto* right = second.ptr<unsigned char>(y);
        auto* first_output = result.first.ptr<unsigned char>(y);
        auto* second_output = result.second.ptr<unsigned char>(y);
        for (std::size_t x = 0; x < width; ++x) {
            const auto strict = exact[source[x]];
            const auto pair = nearest_pair(left[x], right[x], strict.low, strict.high);
            first_output[x] = static_cast<unsigned char>(pair.first);
            second_output[x] = static_cast<unsigned char>(pair.second);
            const int cost = pair.squared_distance(left[x], right[x]);
            if (relative_error && cost) {
                const auto loose = allowed[source[x]];
                const auto relaxed = nearest_pair(left[x], right[x], loose.low, loose.high);
                const int gain = cost - relaxed.squared_distance(left[x], right[x]);
                if (gain > 0)
                    improvements.push_back({static_cast<std::size_t>(y) * width + x, gain, relaxed});
            }
        }
    }
    keep_best_changes(improvements, channel_budget);
    for (const auto& change : improvements) {
        result.first.data[change.offset] = static_cast<unsigned char>(change.values.first);
        result.second.data[change.offset] = static_cast<unsigned char>(change.values.second);
    }
    for (int y = 0; y < observed.rows; ++y) {
        const auto* source = observed.ptr<unsigned char>(y);
        const auto* left = result.first.ptr<unsigned char>(y);
        const auto* right = result.second.ptr<unsigned char>(y);
        auto* long_output = result.companion.ptr<unsigned char>(y);
        for (std::size_t x = 0; x < width; ++x)
            long_output[x] = companion_by_sum_.ptr<unsigned char>(source[x])[left[x] + right[x]];
    }
    return result;
}

SharedExposureProjection ShortExposurePair::project_shared(
    const cv::Mat& observed, const cv::Mat& valid, const std::array<cv::Mat, 4>& bases,
    const std::array<cv::Mat, 4>& proposals, int capture_tolerance, std::size_t channel_budget,
    std::optional<int> retained_separation, std::optional<int> mean_block_side) const {
    check_image(observed);
    if (retained_separation && (*retained_separation < 0 || *retained_separation > 100))
        throw std::invalid_argument("Phase separation must be between 0 and 100 percent");
    if (mean_block_side && (*mean_block_side < 2 || *mean_block_side > max_mean_block_side))
        throw std::invalid_argument("Phase mean block side must be between 2 and 64 pixels");
    if (retained_separation && mean_block_side)
        throw std::invalid_argument("Choose one phase refinement mode");
    if (valid.size() != observed.size() || valid.type() != CV_8UC1)
        throw std::invalid_argument("Expected a matching grayscale sensor mask");
    if (capture_tolerance < 0 || capture_tolerance > 255)
        throw std::invalid_argument("Capture tolerance must be between 0 and 255");

    SharedExposureProjection result;
    for (std::size_t phase = 0; phase < bases.size(); ++phase) {
        check_pair(observed, bases[phase]);
        check_pair(observed, proposals[phase]);
        result.frames[phase] = bases[phase].clone();
    }
    for (auto& companion : result.companions)
        companion.create(observed.size(), CV_8UC3);

    std::vector<ShortExposureCamera::Levels> limits;
    for (int error = 0; error <= capture_tolerance; ++error)
        limits.push_back(camera_.short_values(error, 510));
    std::array<std::size_t, 2> base_changes{};
    for (int y = 0; y < observed.rows; ++y) {
        const auto* measured = observed.ptr<cv::Vec3b>(y);
        const auto* support = valid.ptr<unsigned char>(y);
        for (int x = 0; x < observed.cols; ++x) {
            if (support[x] != 0 && support[x] != 255)
                throw std::invalid_argument("Sensor mask must contain only 0 and 255");
            for (int channel = 0; channel < 3; ++channel) {
                std::array<int, 4> base{};
                int low = -255, high = 255, residual_sum = 0;
                for (std::size_t phase = 0; phase < bases.size(); ++phase) {
                    base[phase] = bases[phase].at<cv::Vec3b>(y, x)[channel];
                    low = std::max(low, -base[phase]);
                    high = std::min(high, 255 - base[phase]);
                    residual_sum += proposals[phase].at<cv::Vec3b>(y, x)[channel] - base[phase];
                }
                const int level = measured[x][channel];
                std::array<int, 2> sums{}, errors{};
                for (std::size_t pair = 0; pair < phase_pairs.size(); ++pair) {
                    const int sum = base[phase_pairs[pair][0]] + base[phase_pairs[pair][1]];
                    sums[pair] = sum;
                    if (support[x] == 0)
                        continue;
                    const int companion = companion_by_sum_.at<unsigned char>(level, sum);
                    const int error = std::abs(camera_.render_level(sum, companion) - level);
                    if (error > capture_tolerance)
                        throw std::invalid_argument("A base pair exceeds the capture tolerance");
                    errors[pair] = error;
                    base_changes[pair] += error != 0;
                    const auto range = limits[error][level];
                    low = std::max(low, ceil_divide(range.low - sum, 2));
                    high = std::min(high, floor_divide(range.high - sum, 2));
                }
                if (low > 0 || high < 0)
                    throw std::logic_error("The common correction excludes the unchanged base");
                // Squared error over the four phases is minimized at the mean residual.
                const int requested = floor_divide(residual_sum + 2, 4);
                const int correction = support[x] ? std::clamp(requested, low, high) : 0;
                result.modified_channels += correction != 0;
                result.constrained_channels += support[x] && correction != requested;
                for (auto& value : base)
                    value += correction;
                std::array<int, 4> shift{};
                if (retained_separation && support[x]) {
                    std::array<int, 4> goals{};
                    for (std::size_t phase = 0; phase < goals.size(); ++phase)
                        goals[phase] = proposals[phase].at<cv::Vec3b>(y, x)[channel];
                    shift = refine_phase_channel(base, goals, *retained_separation);
                    result.phase_refined_channels += shift[0] != 0 || shift[1] != 0;
                }
                for (std::size_t phase = 0; phase < result.frames.size(); ++phase)
                    result.frames[phase].at<cv::Vec3b>(y, x)[channel] =
                        static_cast<unsigned char>(base[phase] + shift[phase]);

                for (std::size_t pair = 0; pair < phase_pairs.size(); ++pair) {
                    const int sum = sums[pair] + 2 * correction;
                    // With no sensor value, the midpoint is only a replay placeholder.
                    const int wanted = support[x] ? level : (sum + 1) / 2;
                    const auto companion = companion_by_sum_.at<unsigned char>(wanted, sum);
                    result.companions[pair].at<cv::Vec3b>(y, x)[channel] = companion;
                    const int error = std::abs(camera_.render_level(sum, companion) - wanted);
                    if (error > errors[pair])
                        throw std::logic_error("The common correction increased replay error");
                    result.peak_error[pair] = std::max(result.peak_error[pair], error);
                    result.changed_channels[pair] += error != 0;
                }
            }
        }
    }
    for (const auto count : base_changes)
        if (count > channel_budget)
            throw std::invalid_argument("A base pair exceeds the capture error channel budget");
    if (mean_block_side)
        result.phase_refined_channels = refine_phase_block_means(result.frames, proposals, valid, *mean_block_side);
    return result;
}

cv::Mat ShortExposurePair::replay(const ShortExposurePairProjection& frames) const {
    check_pair(frames.first, frames.second);
    check_pair(frames.first, frames.companion);
    cv::Mat sensor(frames.first.size(), CV_8UC3);
    const auto width = static_cast<std::size_t>(sensor.cols) * 3;
    for (int y = 0; y < sensor.rows; ++y) {
        const auto* first = frames.first.ptr<unsigned char>(y);
        const auto* second = frames.second.ptr<unsigned char>(y);
        const auto* companion = frames.companion.ptr<unsigned char>(y);
        auto* pixels = sensor.ptr<unsigned char>(y);
        for (std::size_t x = 0; x < width; ++x)
            pixels[x] = static_cast<unsigned char>(camera_.render_level(first[x] + second[x], companion[x]));
    }
    return sensor;
}

cv::Mat ShortExposureCamera::replay(const cv::Mat& short_frame, const cv::Mat& long_frame) const {
    check_pair(short_frame, long_frame);
    cv::Mat result(short_frame.size(), CV_8UC3);
    for (int y = 0; y < short_frame.rows; ++y) {
        const auto* short_pixels = short_frame.ptr<unsigned char>(y);
        const auto* long_pixels = long_frame.ptr<unsigned char>(y);
        auto* output = result.ptr<unsigned char>(y);
        for (size_t i = 0; i < size_t(short_frame.cols) * 3; ++i) {
            output[i] = static_cast<unsigned char>(render_level(short_pixels[i], long_pixels[i]));
        }
    }
    return result;
}

ShortExposureCover::ShortExposureCover(const cv::Mat& observed, const ShortExposureCamera& camera,
                                       int capture_tolerance, std::size_t channel_budget,
                                       cv::Point short_offset, const cv::Mat& valid)
    : observed_(observed.clone()), valid_(valid.clone()), channel_budget_(channel_budget) {
    check_image(observed_);
    if (!valid_.empty()) {
        if (valid_.size() != observed_.size() || valid_.type() != CV_8UC1)
            throw std::invalid_argument("Expected a matching grayscale sensor mask");
        cv::Mat invalid;
        cv::inRange(valid_, cv::Scalar(1), cv::Scalar(254), invalid);
        if (cv::countNonZero(invalid))
            throw std::invalid_argument("Sensor mask must contain only 0 and 255");
    }
    if (short_offset.x <= -observed.cols || short_offset.x >= observed.cols ||
        short_offset.y <= -observed.rows || short_offset.y >= observed.rows)
        throw std::invalid_argument("Short exposure translation must overlap the observation");
    sensor_overlap_ = {std::max(0, short_offset.x), std::max(0, short_offset.y),
                       observed.cols - std::abs(short_offset.x), observed.rows - std::abs(short_offset.y)};
    short_overlap_ = sensor_overlap_ - short_offset;
    cv::Mat missing;
    if (!valid_.empty())
        cv::bitwise_not(valid_(sensor_overlap_), missing);
    const auto bounds_in_short_frame = [&](int tolerance) {
        auto overlap_bounds = camera.bounds(observed_(sensor_overlap_), tolerance);
        if (!missing.empty()) {
            overlap_bounds.lower.setTo(cv::Scalar::all(0), missing);
            overlap_bounds.upper.setTo(cv::Scalar::all(255), missing);
        }
        if (short_offset == cv::Point{})
            return overlap_bounds;
        // The observation places no constraint on short-frame pixels outside the sensor crop.
        ShortExposureBounds limits{cv::Mat(observed_.size(), CV_8UC3, cv::Scalar::all(0)),
                                   cv::Mat(observed_.size(), CV_8UC3, cv::Scalar::all(255))};
        overlap_bounds.lower.copyTo(limits.lower(short_overlap_));
        overlap_bounds.upper.copyTo(limits.upper(short_overlap_));
        return limits;
    };
    exact_ = bounds_in_short_frame(0);
    allowed_ = channel_budget_ ? bounds_in_short_frame(capture_tolerance) : exact_;
}

cv::Mat ShortExposureCover::short_frame_on_sensor(const cv::Mat& short_frame) const {
    check_pair(observed_, short_frame);
    if (sensor_overlap_ == short_overlap_ && valid_.empty())
        return short_frame;
    // Fill slots outside the observed overlap only to construct a complete witness raster.
    cv::Mat on_sensor = observed_.clone();
    const auto valid_overlap = valid_.empty() ? cv::Mat{} : valid_(sensor_overlap_);
    short_frame(short_overlap_).copyTo(on_sensor(sensor_overlap_), valid_overlap);
    return on_sensor;
}

cv::Mat ShortExposureCover::project(const cv::Mat& proposal) const {
    check_pair(observed_, proposal);
    cv::Mat result;
    cv::max(proposal, exact_.lower, result);
    cv::min(result, exact_.upper, result);
    if (!channel_budget_)
        return result;
    // A relaxed choice only consumes one allowed channel. Spend those choices
    // where their independently attainable drop in squared error is largest.
    struct Improvement { size_t offset; int gain; unsigned char pixel; };
    std::vector<Improvement> improvements;
    const auto contiguous = proposal.isContinuous() ? proposal : proposal.clone();
    for (size_t i = 0; i < result.total() * result.elemSize(); ++i) {
        const int original = contiguous.data[i];
        const int extremum = std::clamp(original, int(allowed_.lower.data[i]), int(allowed_.upper.data[i]));
        const int before = original - result.data[i];
        const int after = original - extremum;
        const int gain = before * before - after * after;
        if (gain > 0)
            improvements.push_back({i, gain, static_cast<unsigned char>(extremum)});
    }
    keep_best_changes(improvements, channel_budget_);
    for (const auto& improvement : improvements)
        result.data[improvement.offset] = improvement.pixel;
    return result;
}

ShortExposureCover::CellRange ShortExposureCover::cell_range(size_t i, int width) const {
    return {allowed_.lower.data[i] / width, allowed_.upper.data[i] / width,
            exact_.lower.data[i] / width, exact_.upper.data[i] / width};
}

bool ShortExposureCover::requires_error(const CellRange& range, int digit) {
    return digit < range.exact_first || digit > range.exact_last;
}

void ShortExposureCover::reset_suffix(cv::Mat& cursor, size_t start, int width, size_t allowance) const {
    for (size_t i = start; i < cursor.total() * cursor.elemSize(); ++i) {
        const auto range = cell_range(i, width);
        const int least = allowance ? range.first : range.exact_first;
        cursor.data[i] = static_cast<unsigned char>(least);
        allowance -= requires_error(range, least);
    }
}

cv::Mat ShortExposureCover::first_cell(int width) const {
    cv::Mat cursor(observed_.size(), observed_.type());
    reset_suffix(cursor, 0, width, channel_budget_);
    return cursor;
}

void ShortExposureCover::validate_cell(const cv::Mat& cursor, int width) const {
    check_pair(observed_, cursor);
    if (!cursor.isContinuous())
        throw std::invalid_argument("Expected a contiguous exposure page cursor");
    size_t used = 0;
    for (size_t i = 0; i < cursor.total() * cursor.elemSize(); ++i) {
        const auto range = cell_range(i, width);
        const int digit = cursor.data[i];
        if (digit < range.first || digit > range.last)
            throw std::invalid_argument("Exposure page cursor falls outside the feasible cells");
        used += requires_error(range, digit);
    }
    if (used > channel_budget_)
        throw std::invalid_argument("Exposure page cursor exceeds the capture error budget");
}

bool ShortExposureCover::advance_cell(cv::Mat& cursor, int width) const {
    size_t used = 0;
    const size_t channels = cursor.total() * cursor.elemSize();
    for (size_t i = 0; i < channels; ++i)
        used += requires_error(cell_range(i, width), cursor.data[i]);
    for (size_t i = channels; i > 0; --i) {
        const auto range = cell_range(i - 1, width);
        const int digit = cursor.data[i - 1];
        used -= requires_error(range, digit);
        const bool can_relax = used < channel_budget_;
        const int least = can_relax ? range.first : range.exact_first;
        const int last = can_relax ? range.last : range.exact_last;
        const int next = std::max(digit + 1, least);
        if (next <= last) {
            cursor.data[i - 1] = static_cast<unsigned char>(next);
            reset_suffix(cursor, i, width, channel_budget_ - used - requires_error(range, next));
            return true;
        }
    }
    return false;
}

cv::Mat ShortExposureCover::representative(const cv::Mat& cursor, int width) const {
    cv::Mat candidate(observed_.size(), observed_.type());
    for (size_t i = 0; i < candidate.total() * candidate.elemSize(); ++i) {
        const auto digit = cursor.data[i];
        const auto& bounds = requires_error(cell_range(i, width), digit) ? allowed_ : exact_;
        const int bin = digit * width;
        const int lower = std::max(int(bounds.lower.data[i]), bin);
        const int upper = std::min(int(bounds.upper.data[i]), bin + width - 1);
        candidate.data[i] = static_cast<unsigned char>(std::clamp(int(observed_.data[i]), lower, upper));
    }
    return candidate;
}

} // namespace portrait_selection
