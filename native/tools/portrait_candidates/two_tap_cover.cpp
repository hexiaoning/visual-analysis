#include "two_tap_cover.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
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

} // namespace

TwoTapCover cover_two_tap(const cv::Mat& observed, cv::Point shift, int radius, unsigned maximum_count) {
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

} // namespace portrait_selection
