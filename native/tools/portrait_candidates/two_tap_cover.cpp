#include "two_tap_cover.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <queue>
#include <stdexcept>
#include <utility>

namespace portrait_selection {
namespace {

struct Interval {
    int low;
    int high;
};

Interval intersect(Interval a, Interval b) {
    return {std::max(a.low, b.low), std::min(a.high, b.high)};
}

Interval other_endpoint(int twice_observed, Interval endpoint) {
    return {twice_observed - 1 - endpoint.high, twice_observed - endpoint.low};
}

struct Camera {
    cv::Point shift;
    cv::Rect sensor;
    cv::Size clear_size;

    Camera(cv::Size size, cv::Point offset) {
        if (size.empty() || offset == cv::Point{} || offset.x < -size.width || offset.x > size.width ||
            offset.y < -size.height || offset.y > size.height)
            throw std::invalid_argument("Expected a nonzero two-tap shift within the sensor dimensions");
        if (offset.x < 0 || (offset.x == 0 && offset.y < 0))
            offset = -offset;
        if (size.width > std::numeric_limits<int>::max() - offset.x ||
            size.height > std::numeric_limits<int>::max() - std::abs(offset.y))
            throw std::invalid_argument("Two-tap canvas is too large");
        shift = offset;
        sensor = cv::Rect(0, std::max(0, -shift.y), size.width, size.height);
        clear_size = cv::Size(size.width + shift.x, size.height + std::abs(shift.y));
    }
};

struct Box {
    cv::Mat lower;
    cv::Mat upper;

    Interval at(cv::Point position, int channel) const {
        return {lower.at<cv::Vec3b>(position)[channel], upper.at<cv::Vec3b>(position)[channel]};
    }

    void set(cv::Point position, int channel, Interval interval) {
        lower.at<cv::Vec3b>(position)[channel] = static_cast<std::uint8_t>(interval.low);
        upper.at<cv::Vec3b>(position)[channel] = static_cast<std::uint8_t>(interval.high);
    }

    Box clone() const { return {lower.clone(), upper.clone()}; }
};

struct Split {
    cv::Point position;
    int channel = 0;
    int width = 0;

    int radius() const { return (width + 1) / 2; }
};

struct Leaf {
    Box box;
    Split split;
};

template <typename Callback>
void for_chains(const Camera& camera, Callback visit) {
    std::vector<cv::Point> chain;
    const cv::Rect incoming = camera.sensor + camera.shift;
    for (int y = 0; y < camera.clear_size.height; ++y) {
        for (int x = 0; x < camera.clear_size.width; ++x) {
            const cv::Point start(x, y);
            if (incoming.contains(start))
                continue;
            chain.clear();
            auto point = start;
            for (; camera.sensor.contains(point); point += camera.shift)
                chain.push_back(point);
            chain.push_back(point);
            visit(chain);
        }
    }
}

// Both scans describe exact marginals on a path. The sensor permits two consecutive
// integer sums, so projecting a neighboring interval cannot introduce a hole.
bool tighten(const cv::Mat& observed, const Camera& camera, Box& box, Split& split,
             std::array<std::size_t, 256>* independent_spans = nullptr) {
    std::vector<Interval> prefix;
    bool feasible = true;
    for_chains(camera, [&](const std::vector<cv::Point>& chain) {
        if (!feasible)
            return;
        prefix.resize(chain.size());
        const auto readings = [&](std::size_t i, int c) {
            return 2 * observed.at<cv::Vec3b>(chain[i] - camera.sensor.tl())[c];
        };
        for (int c = 0; c != 3; ++c) {
            prefix[0] = box.at(chain[0], c);
            for (std::size_t i = 1; i < chain.size(); ++i) {
                prefix[i] = intersect(box.at(chain[i], c), other_endpoint(readings(i - 1, c), prefix[i - 1]));
                if (prefix[i].low > prefix[i].high) {
                    feasible = false;
                    return;
                }
            }
            auto tail = box.at(chain.back(), c);
            int largest = 0;
            for (std::size_t i = chain.size(); i-- > 0;) {
                const auto exact = intersect(prefix[i], tail);
                box.set(chain[i], c, exact);
                const int width = exact.high - exact.low;
                largest = std::max(largest, width);
                if (width > split.width)
                    split = {chain[i], c, width};
                if (i > 0)
                    tail = intersect(box.at(chain[i - 1], c), other_endpoint(readings(i - 1, c), tail));
            }
            if (independent_spans)
                ++(*independent_spans)[largest];
        }
    });
    return feasible;
}

bool packing_exceeds_budget(const std::array<std::size_t, 256>& spans, int radius, unsigned budget) {
    // Each independent path can attain a sequence of destinations more than 2r apart.
    const int spacing = 2 * radius + 1;
    for (int width = spacing; width < static_cast<int>(spans.size()); ++width) {
        const auto factor = static_cast<unsigned>(1 + width / spacing);
        for (std::size_t i = 0; i < spans[width]; ++i) {
            if (budget < factor)
                return true;
            budget /= factor;
        }
    }
    return false;
}

void render(const Camera& camera, const Box& box, cv::Mat* center, cv::Mat* first, cv::Mat* second) {
    for_chains(camera, [&](const std::vector<cv::Point>& chain) {
        for (std::size_t i = 0; i < chain.size(); ++i) {
            const auto point = chain[i];
            const bool odd = i % 2 != 0;
            for (int c = 0; c != 3; ++c) {
                const auto range = box.at(point, c);
                if (center)
                    center->at<cv::Vec3b>(point)[c] = static_cast<std::uint8_t>((range.low + range.high + odd) / 2);
                if (first)
                    first->at<cv::Vec3b>(point)[c] = static_cast<std::uint8_t>(odd ? range.high : range.low);
                if (second)
                    second->at<cv::Vec3b>(point)[c] = static_cast<std::uint8_t>(odd ? range.low : range.high);
            }
        }
    });
}

cv::Mat null_filtered_guide(const cv::Mat& midpoint, cv::Point shift) {
    const int border_x = std::max(16, std::abs(shift.x));
    const int border_y = std::max(16, std::abs(shift.y));
    cv::Mat padded;
    cv::copyMakeBorder(midpoint, padded, border_y, border_y, border_x, border_x, cv::BORDER_REFLECT_101);
    cv::Mat filter(padded.size(), CV_32F);
    constexpr double response_width = .16;
    constexpr double attenuation = .94;
    const double x_rate = CV_PI * shift.x / padded.cols;
    const double y_rate = CV_PI * shift.y / padded.rows;
    for (int y = 0; y < filter.rows; ++y) {
        auto* row = filter.ptr<float>(y);
        for (int x = 0; x < filter.cols; ++x) {
            const double response = std::cos(x_rate * x + y_rate * y) / response_width;
            row[x] = static_cast<float>(1. - attenuation * std::exp(-.5 * response * response));
        }
    }

    std::vector<cv::Mat> channels;
    cv::split(padded, channels);
    const cv::Rect crop(border_x, border_y, midpoint.cols, midpoint.rows);
    for (auto& channel : channels) {
        cv::Mat spectrum;
        channel.convertTo(channel, CV_32F);
        cv::dft(channel, spectrum, cv::DFT_COMPLEX_OUTPUT);
        for (int y = 0; y < spectrum.rows; ++y) {
            auto* bins = spectrum.ptr<cv::Vec2f>(y);
            const auto* gain = filter.ptr<float>(y);
            for (int x = 0; x < spectrum.cols; ++x)
                bins[x] *= gain[x];
        }
        cv::idft(spectrum, channel, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
        channel(crop).convertTo(channel, CV_8U);
    }
    cv::Mat guide;
    cv::merge(channels, guide);
    return guide;
}

cv::Mat weighted_guide(const cv::Mat& observed, const Camera& camera, TwoTapWeights weights) {
    const int border = std::max({24, camera.shift.x, std::abs(camera.shift.y)});
    const int top = border + camera.sensor.y;
    const int bottom = border + camera.clear_size.height - camera.sensor.br().y;
    cv::Mat padded;
    cv::copyMakeBorder(observed, padded, top, bottom, border, border + camera.shift.x, cv::BORDER_REFLECT_101);
    cv::Mat response(padded.size(), CV_32FC2);
    const double first = static_cast<double>(weights.first) / (weights.first + weights.second);
    const double second = 1. - first;
    for (int y = 0; y < response.rows; ++y) {
        const double fy = static_cast<double>(y <= response.rows / 2 ? y : y - response.rows) / response.rows;
        auto* line = response.ptr<cv::Vec2f>(y);
        for (int x = 0; x < response.cols; ++x) {
            const double fx = static_cast<double>(x <= response.cols / 2 ? x : x - response.cols) / response.cols;
            const double phase = 2. * std::numbers::pi * (fx * camera.shift.x + fy * camera.shift.y);
            const double real = first + second * std::cos(phase);
            const double imaginary = second * std::sin(phase);
            const double penalty = .035 * (1. + 2. * (fx * fx + fy * fy));
            const double denominator = real * real + imaginary * imaginary + penalty;
            line[x] = {static_cast<float>((real + penalty) / denominator),
                       static_cast<float>(-imaginary / denominator)};
        }
    }
    std::vector<cv::Mat> channels;
    cv::split(padded, channels);
    const cv::Rect crop(border, border, camera.clear_size.width, camera.clear_size.height);
    for (auto& channel : channels) {
        cv::Mat spectrum;
        channel.convertTo(channel, CV_32F);
        cv::dft(channel, spectrum, cv::DFT_COMPLEX_OUTPUT);
        cv::mulSpectrums(spectrum, response, spectrum, 0);
        cv::idft(spectrum, channel, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
        channel(crop).convertTo(channel, CV_8U);
    }
    cv::Mat result;
    cv::merge(channels, result);
    return result;
}

// Every value in a projected interval has an attainable predecessor. The
// quantization bin is wide enough that neighboring predecessor intervals meet.
int restore_weighted_path(const cv::Mat& observed, const Camera& camera, const cv::Mat& guide,
                          TwoTapWeights weights, const std::vector<cv::Point>& chain, int channel,
                          std::vector<Interval>& prefix, cv::Mat& output) {
    prefix.resize(chain.size());
    const auto measured = [&](std::size_t i) {
        return observed.at<cv::Vec3b>(chain[i] - camera.sensor.tl())[channel];
    };
    const auto wanted = [&](std::size_t i) { return static_cast<int>(guide.at<cv::Vec3b>(chain[i])[channel]); };
    const auto propagate = [&](int radius) {
        Interval state = intersect({0, 255}, {wanted(0) - radius, wanted(0) + radius});
        prefix.front() = state;
        for (std::size_t i = 1; i < chain.size(); ++i) {
            const auto next = tap_detail::neighbor(measured(i - 1), {state.low, state.high}, weights);
            state = intersect({next.low, next.high}, {std::max(0, wanted(i) - radius), std::min(255, wanted(i) + radius)});
            if (state.low > state.high)
                return false;
            prefix[i] = state;
        }
        return true;
    };
    int radius = 0;
    if (!propagate(radius)) {
        int high = 1;
        while (high < 255 && !propagate(high)) {
            radius = high;
            high = std::min(255, high * 2);
        }
        if (high == 255 && !propagate(high))
            return -1;
        while (high - radius > 1) {
            const int middle = (high + radius) / 2;
            if (propagate(middle))
                high = middle;
            else
                radius = middle;
        }
        radius = high;
        if (!propagate(radius))
            throw std::logic_error("The certified guide radius lost a feasible weighted path");
    }
    const auto reversed = TwoTapWeights{weights.second, weights.first};
    int value = std::clamp(wanted(chain.size() - 1), prefix.back().low, prefix.back().high);
    for (std::size_t i = chain.size(); i-- > 0;) {
        output.at<cv::Vec3b>(chain[i])[channel] = static_cast<std::uint8_t>(value);
        if (i != 0) {
            const auto range = tap_detail::neighbor(measured(i - 1), {value, value}, reversed);
            const auto allowable = intersect(prefix[i - 1], {range.low, range.high});
            value = std::clamp(wanted(i - 1), allowable.low, allowable.high);
        }
    }
    return radius;
}

// Alternating one offset along a path leaves each exact sensor sum fixed.
// Intersect its allowed offsets to retain the coverage radius at every sample.
void fit_guide_at_fixed_sums(const Camera& camera, const Box& box, const cv::Mat& guide,
                             int radius, cv::Mat& representative) {
    for_chains(camera, [&](const std::vector<cv::Point>& chain) {
        for (int c = 0; c < 3; ++c) {
            Interval allowed_offset{-255, 255};
            std::int64_t discrepancy = 0;
            for (std::size_t i = 0; i < chain.size(); ++i) {
                const auto point = chain[i];
                const int current = representative.at<cv::Vec3b>(point)[c];
                const auto range = box.at(point, c);
                const auto domain = intersect(range, {range.high - radius, range.low + radius});
                const Interval delta{domain.low - current, domain.high - current};
                const int wanted = guide.at<cv::Vec3b>(point)[c] - current;
                const bool even = i % 2 == 0;
                discrepancy += even ? wanted : -wanted;
                allowed_offset = intersect(allowed_offset, even ? delta : Interval{-delta.high, -delta.low});
            }
            if (allowed_offset.low > allowed_offset.high)
                throw std::logic_error("A two-tap midpoint must admit zero offset");
            const int wanted_offset = static_cast<int>(std::lround(static_cast<double>(discrepancy) /
                                                                    static_cast<double>(chain.size())));
            const int offset = std::clamp(wanted_offset, allowed_offset.low, allowed_offset.high);
            for (std::size_t i = 0; i < chain.size(); ++i) {
                auto& value = representative.at<cv::Vec3b>(chain[i])[c];
                value = static_cast<std::uint8_t>(value + (i % 2 == 0 ? offset : -offset));
            }
        }
    });
}

constexpr std::array luma_weights{29, 150, 77};

struct PathScore {
    std::int64_t contrast = std::numeric_limits<std::int64_t>::min();
    std::int64_t distance{};

    bool valid() const { return contrast != std::numeric_limits<std::int64_t>::min(); }
};

bool better(PathScore trial, PathScore old) {
    return trial.contrast > old.contrast || (trial.contrast == old.contrast && trial.distance < old.distance);
}

void maximize_path(const cv::Mat& observed, const Camera& camera, const Box& domain,
                   const cv::Mat& anchor, const std::vector<cv::Point>& chain, const std::vector<int>& signs,
                   int channel, int direction, std::vector<std::array<std::uint8_t, 256>>& predecessor,
                   cv::Mat& output) {
    std::array<PathScore, 256> previous, current;
    predecessor.resize(chain.size());
    for (std::size_t i = 0; i < chain.size(); ++i) {
        const auto at = chain[i];
        const auto range = domain.at(at, channel);
        const int prior = anchor.at<cv::Vec3b>(at)[channel];
        const int weight = direction * signs[i] * luma_weights[channel];
        current.fill({});
        const int sum = i == 0 ? 0 : 2 * observed.at<cv::Vec3b>(chain[i - 1] - camera.sensor.tl())[channel];
        for (int value = range.low; value <= range.high; ++value) {
            PathScore base{0, 0};
            if (i != 0) {
                base = {};
                for (const int v : {sum - value - 1, sum - value}) {
                    if (v >= 0 && v <= 255 && previous[v].valid() && better(previous[v], base)) {
                        base = previous[v];
                        predecessor[i][value] = static_cast<std::uint8_t>(v);
                    }
                }
                if (!base.valid())
                    continue;
            }
            const int delta = value - prior;
            current[value] = {base.contrast + weight * value, base.distance + delta * delta};
        }
        previous.swap(current);
    }
    int value = 0;
    for (int v = 1; v < 256; ++v) {
        if (better(previous[v], previous[value]))
            value = v;
    }
    if (!previous[value].valid())
        throw std::logic_error("The exact contrast search lost a feasible path");
    for (std::size_t i = chain.size(); i-- > 0;) {
        output.at<cv::Vec3b>(chain[i])[channel] = static_cast<std::uint8_t>(value);
        if (i != 0)
            value = predecessor[i][value];
    }
}

std::int64_t read_contrast(const cv::Mat& image, const TwoTapContrast& feature) {
    const auto sum = [&](cv::Rect area) {
        std::int64_t total = 0;
        for (int y = area.y; y < area.y + area.height; ++y) {
            const auto* row = image.ptr<cv::Vec3b>(y);
            for (int x = area.x; x < area.x + area.width; ++x) {
                for (int c = 0; c < 3; ++c)
                    total += luma_weights[c] * row[x][c];
            }
        }
        return total;
    };
    return sum(feature.positive) - sum(feature.negative);
}

cv::Mat path_parity(const Camera& camera) {
    cv::Mat result(camera.clear_size, CV_8U);
    for_chains(camera, [&](const std::vector<cv::Point>& chain) {
        for (std::size_t i = 0; i < chain.size(); ++i)
            result.at<std::uint8_t>(chain[i]) = static_cast<std::uint8_t>(i % 2);
    });
    return result;
}

cv::Mat interpolate_on_paths(const cv::Mat& parity, const cv::Mat& first, const cv::Mat& second,
                              int part, int count) {
    cv::Mat result(first.size(), CV_8UC3);
    std::array<std::uint8_t, 256 * 16> quotient{};
    for (int n = 0; n < 256 * count; ++n)
        quotient[n] = static_cast<std::uint8_t>(n / count);
    for (int y = 0; y < result.rows; ++y) {
        const auto* a = first.ptr<cv::Vec3b>(y);
        const auto* b = second.ptr<cv::Vec3b>(y);
        const auto* phase = parity.ptr<std::uint8_t>(y);
        auto* dest = result.ptr<cv::Vec3b>(y);
        for (int x = 0; x < result.cols; ++x) {
            // Alternating floor and ceil keeps each rounded pair sum within the original integer bin.
            const int round = phase[x] * (count - 1);
            for (int c = 0; c < 3; ++c)
                dest[x][c] = quotient[(count - part) * a[x][c] + part * b[x][c] + round];
        }
    }
    return result;
}

using Signature = std::array<std::int64_t, 4>;

Signature signature(const cv::Mat& image, const std::vector<TwoTapContrast>& features) {
    Signature result{};
    for (std::size_t i = 0; i < features.size(); ++i)
        result[i] = read_contrast(image, features[i]);
    return result;
}

struct SignatureCell {
    Signature low;
    Signature high;
    std::int64_t upper{};

    bool operator<(const SignatureCell& other) const { return upper < other.upper; }
};

TwoTapJointRadius bound_joint_radius(SignatureCell domain, const std::vector<TwoTapJointDirection>& directions,
                                     const std::vector<Signature>& choices, const std::vector<Signature>& witnesses) {
    std::int64_t lower = 0;
    for (const auto& witness : witnesses) {
        std::int64_t nearest = std::numeric_limits<std::int64_t>::max();
        for (const auto& candidate : choices) {
            std::int64_t distance = 0;
            for (std::size_t j = 0; j < witness.size(); ++j)
                distance = std::max(distance, static_cast<std::int64_t>(std::abs(witness[j] - candidate[j])));
            nearest = std::min(nearest, distance);
        }
        lower = std::max(lower, nearest);
    }
    std::priority_queue<SignatureCell> cells;
    const auto add = [&](SignatureCell cell) {
        for (const auto& direction : directions) {
            std::int64_t low = 0, high = 0;
            for (std::size_t j = 0; j < cell.low.size(); ++j) {
                const int sign = direction.signs[j];
                low += sign * (sign < 0 ? cell.high[j] : cell.low[j]);
                high += sign * (sign < 0 ? cell.low[j] : cell.high[j]);
            }
            if (high < direction.range.minimum || low > direction.range.maximum)
                return;
        }
        cell.upper = std::numeric_limits<std::int64_t>::max();
        for (const auto& candidate : choices) {
            std::int64_t farthest = 0;
            for (std::size_t j = 0; j < candidate.size(); ++j)
                farthest = std::max({farthest, cell.high[j] - candidate[j], candidate[j] - cell.low[j]});
            cell.upper = std::min(cell.upper, farthest);
            if (cell.upper <= lower)
                return;
        }
        cells.push(std::move(cell));
    };
    add(domain);
    constexpr int split_budget = 8192;
    for (int i = 0; i < split_budget && !cells.empty(); ++i) {
        auto cell = cells.top();
        std::size_t axis = 0;
        for (std::size_t j = 1; j < cell.low.size(); ++j) {
            if (cell.high[j] - cell.low[j] > cell.high[axis] - cell.low[axis])
                axis = j;
        }
        if (cell.low[axis] == cell.high[axis])
            break; // This remaining cell may be in the outer bound only.
        cells.pop();
        auto right = cell;
        const auto pivot = cell.low[axis] + (cell.high[axis] - cell.low[axis]) / 2;
        cell.high[axis] = pivot;
        right.low[axis] = pivot + 1;
        add(cell);
        add(right);
    }
    return {lower, cells.empty() ? lower : std::max(lower, cells.top().upper)};
}

void remove_duplicate_signatures(std::vector<Signature>& values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

} // namespace

TwoTapCover cover_two_tap(const cv::Mat& observed, cv::Point shift, int radius, unsigned maximum_count,
                         bool suppress_null_stripes) {
    if (observed.type() != CV_8UC3 || radius < 0 || radius > 255 || maximum_count == 0)
        throw std::invalid_argument("Expected an RGB8 observation, radius 0–255, and a positive candidate count");
    const Camera camera(observed.size(), shift);
    TwoTapCover result;
    result.shift = camera.shift;
    result.clear_size = camera.clear_size;

    Leaf root{{cv::Mat(camera.clear_size, CV_8UC3, cv::Scalar::all(0)),
               cv::Mat(camera.clear_size, CV_8UC3, cv::Scalar::all(255))}, {}};
    if (!tighten(observed, camera, root.box, root.split, &result.independent_span_counts))
        return result;

    result.single_radius = root.split.radius();
    int high = result.single_radius;
    while (result.minimum_budget_radius < high) {
        const int middle = (result.minimum_budget_radius + high) / 2;
        if (packing_exceeds_budget(result.independent_span_counts, middle, maximum_count))
            result.minimum_budget_radius = middle + 1;
        else
            high = middle;
    }
    result.first_witness.create(camera.clear_size, CV_8UC3);
    result.second_witness.create(camera.clear_size, CV_8UC3);
    render(camera, root.box, nullptr, &result.first_witness, &result.second_witness);

    cv::Mat guide;
    if (suppress_null_stripes && result.single_radius > 0) {
        cv::Mat midpoint(camera.clear_size, CV_8UC3);
        render(camera, root.box, &midpoint, nullptr, nullptr);
        guide = null_filtered_guide(midpoint, camera.shift);
    }

    std::vector<Leaf> leaves;
    leaves.push_back(std::move(root));
    while (leaves.size() < maximum_count) {
        const auto worst = std::max_element(leaves.begin(), leaves.end(), [](const Leaf& a, const Leaf& b) {
            return a.split.width < b.split.width;
        });
        const auto split = worst->split;
        if (split.radius() <= std::max(radius, result.minimum_budget_radius))
            break;

        auto upper = worst->box.clone();
        const auto range = upper.at(split.position, split.channel);
        const int middle = (range.low + range.high) / 2;
        worst->box.set(split.position, split.channel, {range.low, middle});
        upper.set(split.position, split.channel, {middle + 1, range.high});
        worst->split = {};
        Split other;
        if (!tighten(observed, camera, worst->box, worst->split) || !tighten(observed, camera, upper, other))
            throw std::logic_error("A split of an exact two-tap marginal lost a feasible child");
        leaves.push_back({std::move(upper), other});
    }

    result.representatives.reserve(leaves.size());
    for (const auto& leaf : leaves) {
        cv::Mat center(camera.clear_size, CV_8UC3);
        render(camera, leaf.box, &center, nullptr, nullptr);
        if (!guide.empty() && leaf.split.radius() > 0)
            fit_guide_at_fixed_sums(camera, leaf.box, guide, leaf.split.radius(), center);
        result.representatives.push_back({std::move(center), leaf.split.radius()});
    }
    return result;
}

cv::Mat replay_two_tap(const cv::Mat& clear, cv::Size sensor, cv::Point shift) {
    const Camera camera(sensor, shift);
    if (clear.size() != camera.clear_size || clear.type() != CV_8UC3)
        throw std::invalid_argument("Invalid two-tap clear raster");
    cv::Mat result(sensor, CV_8UC3);
    for (int y = 0; y < result.rows; ++y) {
        auto* row = result.ptr<cv::Vec3b>(y);
        const auto* first = clear.ptr<cv::Vec3b>(y + camera.sensor.y);
        const auto* second = clear.ptr<cv::Vec3b>(y + camera.sensor.y + camera.shift.y) + camera.shift.x;
        for (int x = 0; x < result.cols; ++x) {
            for (int c = 0; c != 3; ++c)
                row[x][c] = static_cast<std::uint8_t>((first[x][c] + second[x][c] + 1) / 2);
        }
    }
    return result;
}

WeightedTwoTapResult reconstruct_weighted_two_tap(const cv::Mat& observed, cv::Point shift, TwoTapWeights weights) {
    if (observed.type() != CV_8UC3)
        throw std::invalid_argument("Expected an RGB8 observation");
    tap_detail::validate(weights);
    const Camera camera(observed.size(), shift);
    if (camera.shift != shift)
        std::swap(weights.first, weights.second);
    const auto guide = weighted_guide(observed, camera, weights);
    WeightedTwoTapResult result{camera.shift, weights, camera.clear_size, guide.clone(), guide, 0};
    std::vector<Interval> prefix;
    bool feasible = true;
    for_chains(camera, [&](const std::vector<cv::Point>& chain) {
        if (!feasible || chain.size() == 1)
            return;
        for (int c = 0; c < 3; ++c) {
            const int radius = restore_weighted_path(observed, camera, guide, weights, chain, c, prefix, result.image);
            if (radius < 0) {
                feasible = false;
                return;
            }
            result.guide_radius = std::max(result.guide_radius, radius);
        }
    });
    if (!feasible)
        result.image.release();
    return result;
}

cv::Mat replay_weighted_two_tap(const cv::Mat& clear, cv::Size sensor, cv::Point shift, TwoTapWeights weights) {
    tap_detail::validate(weights);
    if (weights.first == weights.second)
        return replay_two_tap(clear, sensor, shift);
    const Camera camera(sensor, shift);
    if (clear.size() != camera.clear_size || clear.type() != CV_8UC3)
        throw std::invalid_argument("Invalid weighted two-tap clear raster");
    if (camera.shift != shift)
        std::swap(weights.first, weights.second);
    const int total = weights.first + weights.second;
    cv::Mat output(sensor, CV_8UC3);
    for (int y = 0; y < output.rows; ++y) {
        auto* row = output.ptr<cv::Vec3b>(y);
        const auto* first = clear.ptr<cv::Vec3b>(y + camera.sensor.y);
        const auto* second = clear.ptr<cv::Vec3b>(y + camera.sensor.y + camera.shift.y) + camera.shift.x;
        for (int x = 0; x < output.cols; ++x) {
            for (int c = 0; c < 3; ++c)
                row[x][c] = static_cast<std::uint8_t>((weights.first * first[x][c] +
                                                      weights.second * second[x][c] + total / 2) / total);
        }
    }
    return output;
}

TwoTapContrastAudit audit_two_tap_contrasts(const cv::Mat& observed, cv::Point shift,
                                           const std::vector<TwoTapContrast>& features, int maximum_deviation,
                                           int subdivisions_per_side, bool joint_cover) {
    if (observed.type() != CV_8UC3 || features.empty() || maximum_deviation < 0 || maximum_deviation > 255)
        throw std::invalid_argument("Expected an RGB8 observation, a contrast list, and a deviation of 0–255");
    if (subdivisions_per_side < 1 || subdivisions_per_side > 16)
        throw std::invalid_argument("Expected one to sixteen contrast subdivisions per side");
    const Camera camera(observed.size(), shift);
    const auto area = [&](cv::Rect r) {
        if (r.empty() || r.x < 0 || r.y < 0 || r.width > camera.clear_size.width - r.x ||
            r.height > camera.clear_size.height - r.y)
            throw std::invalid_argument("A contrast rectangle must lie inside the clear raster");
        return static_cast<std::int64_t>(r.width) * r.height;
    };
    if (joint_cover && (features.size() < 2 || features.size() > 4))
        throw std::invalid_argument("Joint contrast coverage requires two to four contrasts");
    const auto first_area = area(features.front().positive);
    for (const auto& feature : features) {
        if (area(feature.positive) != area(feature.negative))
            throw std::invalid_argument("The two contrast rectangles must have equal area");
        if (joint_cover && area(feature.positive) != first_area)
            throw std::invalid_argument("All rectangles must have equal area in joint contrast coverage");
    }
    TwoTapContrastAudit result{camera.shift, camera.clear_size, {}, {}, std::nullopt};
    Box box{cv::Mat(camera.clear_size, CV_8UC3, cv::Scalar::all(0)),
            cv::Mat(camera.clear_size, CV_8UC3, cv::Scalar::all(255))};
    Split widest;
    if (!tighten(observed, camera, box, widest))
        return result;

    result.anchor.create(camera.clear_size, CV_8UC3);
    render(camera, box, &result.anchor, nullptr, nullptr);
    if (widest.radius() != 0) {
        const cv::Mat clean = null_filtered_guide(result.anchor, camera.shift);
        fit_guide_at_fixed_sums(camera, box, clean, widest.radius(), result.anchor);
    }
    if (maximum_deviation < 255) {
        cv::Mat lower, upper;
        const auto distance = cv::Scalar::all(maximum_deviation);
        cv::subtract(result.anchor, distance, lower);
        cv::add(result.anchor, distance, upper);
        cv::max(box.lower, lower, box.lower);
        cv::min(box.upper, upper, box.upper);
        Split limited;
        if (!tighten(observed, camera, box, limited))
            throw std::logic_error("The exact contrast search must admit its anchor");
    }
    std::vector<int> signs;
    std::vector<std::array<std::uint8_t, 256>> predecessor;
    const auto parity = subdivisions_per_side > 1 || joint_cover ? path_parity(camera) : cv::Mat{};
    const auto optimize = [&](const std::vector<std::pair<const TwoTapContrast*, int>>& terms) {
        TwoTapContrastRange range;
        range.minimum_witness = result.anchor.clone();
        range.maximum_witness = result.anchor.clone();
        for_chains(camera, [&](const std::vector<cv::Point>& chain) {
            signs.resize(chain.size());
            bool active = false;
            for (std::size_t i = 0; i < chain.size(); ++i) {
                signs[i] = 0;
                for (const auto& [feature, sign] : terms) {
                    signs[i] += sign * (static_cast<int>(feature->positive.contains(chain[i])) -
                                        feature->negative.contains(chain[i]));
                }
                active |= signs[i] != 0;
            }
            if (active) {
                for (int c = 0; c < 3; ++c) {
                    maximize_path(observed, camera, box, result.anchor, chain, signs, c, -1, predecessor,
                                  range.minimum_witness);
                    maximize_path(observed, camera, box, result.anchor, chain, signs, c, 1, predecessor,
                                  range.maximum_witness);
                }
            }
        });
        const auto value = [&](const cv::Mat& image) {
            std::int64_t total = 0;
            for (const auto& [feature, sign] : terms)
                total += sign * read_contrast(image, *feature);
            return total;
        };
        range.anchor_value = value(result.anchor);
        range.minimum = value(range.minimum_witness);
        range.maximum = value(range.maximum_witness);
        std::vector values{range.minimum, range.anchor_value, range.maximum};
        for (const auto& witness : {range.minimum_witness, range.maximum_witness}) {
            for (int step = 1; step < subdivisions_per_side; ++step) {
                auto image = interpolate_on_paths(parity, result.anchor, witness, step, subdivisions_per_side);
                const auto current = value(image);
                if (std::find(values.begin(), values.end(), current) == values.end()) {
                    values.push_back(current);
                    range.samples.push_back({std::move(image), current});
                }
            }
        }
        std::sort(values.begin(), values.end());
        for (std::size_t j = 1; j < values.size(); ++j)
            range.cover_radius = std::max(range.cover_radius, (values[j] - values[j - 1]) / 2);
        return range;
    };
    result.ranges.reserve(features.size());
    for (const auto& feature : features)
        result.ranges.push_back(optimize({{&feature, 1}}));
    if (!joint_cover)
        return result;

    auto& joint = result.joint.emplace();
    for (unsigned subset = 0; subset < (1u << (features.size() - 1)); ++subset) {
        std::array<int, 4> direction{1};
        std::vector<std::pair<const TwoTapContrast*, int>> terms{{&features.front(), 1}};
        for (std::size_t j = 1; j < features.size(); ++j) {
            direction[j] = subset & (1u << (j - 1)) ? -1 : 1;
            terms.emplace_back(&features[j], direction[j]);
        }
        auto range = optimize(terms);
        joint.anchor_l1_radius = std::max({joint.anchor_l1_radius, range.maximum - range.anchor_value,
                                           range.anchor_value - range.minimum});
        joint.directions.push_back({direction, std::move(range)});
    }
    const auto collect = [&](std::vector<Signature>& bank, const TwoTapContrastRange& range) {
        bank.push_back(signature(range.minimum_witness, features));
        bank.push_back(signature(range.maximum_witness, features));
        for (const auto& sample : range.samples)
            bank.push_back(signature(sample.image, features));
    };
    SignatureCell domain{};
    auto axes = std::vector{signature(result.anchor, features)};
    for (std::size_t j = 0; j < features.size(); ++j) {
        domain.low[j] = result.ranges[j].minimum;
        domain.high[j] = result.ranges[j].maximum;
        collect(axes, result.ranges[j]);
    }
    remove_duplicate_signatures(axes);
    auto combined = axes;
    for (const auto& direction : joint.directions)
        collect(combined, direction.range);
    remove_duplicate_signatures(combined);
    auto witnesses = combined;
    for (std::size_t i = 1; i < joint.directions.size(); ++i) {
        const auto& first = joint.directions[i - 1].range;
        const auto& second = joint.directions[i].range;
        for (const auto& a : {first.minimum_witness, first.maximum_witness}) {
            for (const auto& b : {second.minimum_witness, second.maximum_witness})
                witnesses.push_back(signature(interpolate_on_paths(parity, a, b, 1, 2), features));
        }
    }
    remove_duplicate_signatures(witnesses);
    joint.axis_bank = bound_joint_radius(domain, joint.directions, axes, witnesses);
    joint.joint_bank = bound_joint_radius(domain, joint.directions, combined, witnesses);
    joint.joint_bank.upper_bound = std::min(joint.joint_bank.upper_bound, joint.axis_bank.upper_bound);
    return result;
}

} // namespace portrait_selection
