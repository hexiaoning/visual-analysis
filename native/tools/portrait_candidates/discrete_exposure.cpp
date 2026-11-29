#include "discrete_exposure.h"
#include "band_motion.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace portrait_selection {
namespace {

constexpr int side = 512;
constexpr int evidence_side = 192;
constexpr std::array<std::array<size_t, 2>, 2> pairs{{{0, 3}, {1, 2}}};
constexpr std::array<float, 3> ratios{.36f, .50f, .64f};
constexpr std::array<double, 3> sigmas{.65, 1.28, 2.22};

using Planes = std::array<cv::Mat, 3>;
using LocalCosts = std::array<RegionResponses, 2>;

cv::Mat gaussian(const cv::Mat& input, double sigma) {
    cv::Mat output;
    cv::GaussianBlur(input, output, {}, sigma, 0., cv::BORDER_REFLECT_101);
    return output;
}

cv::Mat luminance(const cv::Mat& input) {
    cv::Mat reduced, linear;
    cv::resize(input, reduced, {evidence_side, evidence_side}, 0, 0, cv::INTER_AREA);
    reduced.convertTo(linear, CV_32FC3, 1. / 255.);
    cv::pow(linear, 2.2, linear);
    cv::Mat result;
    cv::transform(linear, result, cv::Matx13f(.0722f, .7152f, .2126f));
    return result;
}

Planes signed_planes(const cv::Mat& luminance) {
    const auto near = gaussian(luminance, .8);
    Planes output;
    output[0] = near - gaussian(luminance, 2.3);
    cv::Sobel(near, output[1], CV_32F, 1, 0, 3, .125, 0., cv::BORDER_REFLECT_101);
    cv::Sobel(near, output[2], CV_32F, 0, 1, 3, .125, 0., cv::BORDER_REFLECT_101);
    return output;
}

int fold(int x, int y) { return (x / 8 + y / 7) % 2; }

struct CameraFit {
    double sigma = sigmas.front();
    double gain = 1.;
    double bias = 0.;
};

cv::Mat gain_bias(const cv::Mat& input, const CameraFit& model) {
    cv::Mat adjusted;
    input.convertTo(adjusted, CV_32FC1, model.gain, model.bias);
    cv::min(adjusted, 1., adjusted);
    cv::max(adjusted, 0., adjusted);
    return adjusted;
}

CameraFit fit_camera(const cv::Mat& observed, const cv::Mat& carrier, const cv::Mat& region_max,
                     const Planes& reference, int selected_fold) {
    std::vector<cv::Point> background;
    for (int y = 0; y < evidence_side; ++y)
        for (int x = 0; x < evidence_side; ++x)
            if (fold(x, y) == selected_fold && region_max.at<float>(y, x) < .03f)
                background.emplace_back(x, y);
    if (background.empty())
        throw std::invalid_argument("Insufficient exterior pixels for exposure fitting");

    const auto count = static_cast<double>(background.size());
    double observed_mean = 0., power = 0.;
    for (const auto p : background) {
        const auto raw = static_cast<double>(observed.at<float>(p));
        observed_mean += raw;
        power += raw * raw;
    }
    observed_mean /= count;
    power = power / count + 1.e-6;

    CameraFit best;
    double best_error = std::numeric_limits<double>::infinity();
    for (const auto sigma : sigmas) {
        const auto visible = gaussian(carrier, sigma);
        double mean = 0.;
        for (const auto p : background)
            mean += visible.at<float>(p);
        mean /= count;
        double covariance = 0., variance = 0.;
        for (const auto p : background) {
            const double v = visible.at<float>(p) - mean;
            covariance += v * (observed.at<float>(p) - observed_mean);
            variance += v * v;
        }
        const auto gain = std::clamp(covariance / (variance + 1.e-6), .65, 1.5);
        const CameraFit current{sigma, gain, std::clamp(observed_mean - gain * mean, -.1, .1)};
        const auto corrected = gain_bias(visible, current);
        const auto predicted = signed_planes(corrected);
        double photometric = 0., texture = 0.;
        for (const auto p : background) {
            const double y = observed.at<float>(p) - corrected.at<float>(p);
            photometric += y * y;
            for (size_t i = 0; i < reference.size(); ++i) {
                const double v = reference[i].at<float>(p) - predicted[i].at<float>(p);
                texture += v * v;
            }
        }
        const auto error = (photometric / power + .5 * texture) / count;
        if (error < best_error) {
            best_error = error;
            best = current;
        }
    }
    return best;
}

LocalCosts region_error(const cv::Mat& predicted, const Planes& expected, const cv::Mat& power,
                        const std::array<cv::Mat, 4>& regions) {
    const auto measured = signed_planes(predicted);
    std::array<std::array<double, 4>, 2> sums{}, weights{};
    for (int y = 0; y < evidence_side; ++y) {
        const auto* power_row = power.ptr<float>(y);
        for (int x = 0; x < evidence_side; ++x) {
            const auto at = cv::Point(x, y);
            float square = 0.f;
            for (size_t c = 0; c < expected.size(); ++c) {
                const float d = expected[c].at<float>(at) - measured[c].at<float>(at);
                square += d * d;
            }
            const auto error = square / std::max(power_row[x], 2.e-5f);
            const auto group = static_cast<size_t>(fold(x, y));
            for (size_t part = 0; part < regions.size(); ++part) {
                const float w = regions[part].at<float>(at);
                sums[group][part] += w * error;
                weights[group][part] += w;
            }
        }
    }
    LocalCosts output{};
    for (size_t f = 0; f < output.size(); ++f)
        for (size_t p = 0; p < output[f].size(); ++p)
            output[f][p] = static_cast<float>(sums[f][p] / std::max(1.e-6, weights[f][p]));
    return output;
}

RegionResponses held_out_errors(const cv::Mat& first, const cv::Mat& second, const CameraFit& camera,
                                const Planes& expected, const cv::Mat& power,
                                const std::array<cv::Mat, 4>& regions, size_t fitting_fold) {
    RegionResponses fitting, held_out{};
    fitting.fill(std::numeric_limits<float>::infinity());
    for (const float ratio : ratios) {
        const cv::Mat image = first * ratio + second * (1.f - ratio);
        const auto signal = gain_bias(gaussian(image, camera.sigma), camera);
        const auto costs = region_error(signal, expected, power, regions);
        for (size_t p = 0; p < fitting.size(); ++p) {
            if (costs[fitting_fold][p] < fitting[p]) {
                fitting[p] = costs[fitting_fold][p];
                held_out[p] = costs[1 - fitting_fold][p];
            }
        }
    }
    return held_out;
}

FoldResponses votes(const cv::Mat& observed, const std::array<cv::Mat, 2>& fixed,
                    const std::array<cv::Mat, 2>& shifted, const std::array<cv::Mat, 4>& regions) {
    const cv::Mat carrier = (fixed[0] + fixed[1] + shifted[0] + shifted[1]) * .25f;
    const auto reference = signed_planes(observed);
    const cv::Mat power = reference[0].mul(reference[0]) + reference[1].mul(reference[1]) +
                          reference[2].mul(reference[2]);
    cv::Mat region_max = regions[0].clone();
    for (size_t p = 1; p < regions.size(); ++p)
        cv::max(region_max, regions[p], region_max);
    FoldResponses output;
    for (size_t f = 0; f < output.size(); ++f) {
        const auto model = fit_camera(observed, carrier, region_max, reference, static_cast<int>(f));
        const auto v = held_out_errors(fixed[0], fixed[1], model, reference, power, regions, f);
        const auto w = held_out_errors(shifted[0], shifted[1], model, reference, power, regions, f);
        for (size_t p = 0; p < v.size(); ++p)
            output[f][p] = (v[p] - w[p]) / std::max((v[p] + w[p]) * .5f, .01f);
    }
    return output;
}

RegionResponses resolve(const FoldResponses& input, std::string_view pattern) {
    RegionResponses weights;
    constexpr std::array<size_t, 4> bit{0, 0, 1, 2};
    for (size_t p = 0; p < weights.size(); ++p) {
        if (input[0][p] > .012f && input[1][p] > .012f)
            weights[p] = 1.f;
        else if (input[0][p] < -.012f && input[1][p] < -.012f)
            weights[p] = 0.f;
        else
            weights[p] = static_cast<float>(pattern[bit[p]] - '0');
    }
    return weights;
}

std::array<cv::Mat, 2> compose(const std::array<cv::Mat, 2>& fixed, const cv::Mat& shifted_first,
                              const std::array<cv::Mat, 4>& masks, const RegionResponses& limits) {
    std::array<cv::Mat, 2> formed{cv::Mat(side, side, CV_8UC3), cv::Mat(side, side, CV_8UC3)};
    for (int y = 0; y < side; ++y) {
        const auto* f0 = fixed[0].ptr<cv::Vec3b>(y);
        const auto* f1 = fixed[1].ptr<cv::Vec3b>(y);
        const auto* s0 = shifted_first.ptr<cv::Vec3b>(y);
        auto* out0 = formed[0].ptr<cv::Vec3b>(y);
        auto* out1 = formed[1].ptr<cv::Vec3b>(y);
        for (int x = 0; x < side; ++x) {
            float mass = 0.f, sum = 0.f;
            for (size_t p = 0; p < masks.size(); ++p) {
                const auto w = masks[p].ptr<float>(y)[x];
                mass += w;
                sum += (limits[p] - .5f) * w;
            }
            const float mix = std::clamp(.5f + sum / std::max(.34f, mass), 0.f, 1.f);
            for (int c = 0; c < 3; ++c) {
                const int total = f0[x][c] + f1[x][c];
                const auto candidate = cvRound(f0[x][c] * (1.f - mix) + s0[x][c] * mix);
                const int first = std::clamp(candidate, std::max(0, total - 255), std::min(255, total));
                out0[x][c] = static_cast<unsigned char>(first);
                out1[x][c] = static_cast<unsigned char>(total - first);
            }
        }
    }
    return formed;
}

cv::Mat pixel_coordinates(int extent) {
    cv::Mat coordinates(extent, extent, CV_32FC2);
    for (int y = 0; y < extent; ++y) {
        auto* row = coordinates.ptr<cv::Vec2f>(y);
        for (int x = 0; x < extent; ++x)
            row[x] = {static_cast<float>(x), static_cast<float>(y)};
    }
    return coordinates;
}

cv::Mat flow_gray(const cv::Mat& input) {
    cv::Mat gray, small;
    cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, small, {evidence_side, evidence_side}, 0, 0, cv::INTER_AREA);
    return small;
}

struct MotionField {
    cv::Mat vectors;
    cv::Mat reliability;
};

MotionField reliable_motion(const cv::Mat& forward, const cv::Mat& backward, const cv::Mat& grid) {
    cv::Mat reverse, confidence(evidence_side, evidence_side, CV_32FC1);
    cv::remap(backward, reverse, grid + forward, {}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    for (int y = 0; y < evidence_side; ++y) {
        auto* weight = confidence.ptr<float>(y);
        for (int x = 0; x < evidence_side; ++x) {
            const auto miss = forward.at<cv::Vec2f>(y, x) + reverse.at<cv::Vec2f>(y, x);
            weight[x] = 1.f / (1.f + miss.dot(miss) / 2.25f);
        }
    }
    return {(forward - reverse) * .5f, std::move(confidence)};
}

cv::Mat extrapolate(const MotionField& motion, const std::array<cv::Mat, 4>& masks, const RegionResponses& caps) {
    cv::Mat field, reliable;
    cv::resize(motion.vectors, field, {side, side});
    field *= static_cast<float>(side) / evidence_side;
    cv::resize(motion.reliability, reliable, {side, side});
    for (int y = 0; y < side; ++y) {
        auto* directions = field.ptr<cv::Vec2f>(y);
        const auto* trust = reliable.ptr<float>(y);
        for (int x = 0; x < side; ++x) {
            const auto v = directions[x];
            const auto length = std::max(.01f, std::sqrt(v.dot(v)));
            float scale = 0.f;
            for (size_t p = 0; p < masks.size(); ++p)
                scale += masks[p].at<float>(y, x) * (std::min(1.65f * length, caps[p]) / length);
            directions[x] *= scale * trust[x] * 1.20f;
        }
    }
    return field;
}

float minimum_jacobian(const cv::Mat& map) {
    float minimum = std::numeric_limits<float>::infinity();
    for (int y = 0; y + 1 < side; ++y) {
        const auto* front = map.ptr<cv::Vec2f>(y);
        const auto* next = map.ptr<cv::Vec2f>(y + 1);
        for (int x = 0; x + 1 < side; ++x) {
            const auto dx = front[x + 1] - front[x];
            const auto dy = next[x] - front[x];
            minimum = std::min(minimum, dx[0] * dy[1] - dx[1] * dy[0]);
        }
    }
    return minimum;
}

std::array<cv::Mat, 2> warped_pair(const std::array<cv::Mat, 2>& seed, const std::array<MotionField, 2>& direction,
                                  const std::array<cv::Mat, 4>& masks, const RegionResponses& caps,
                                  const cv::Mat& coordinates) {
    std::array<cv::Mat, 2> field{extrapolate(direction[0], masks, caps), extrapolate(direction[1], masks, caps)};
    std::array<cv::Mat, 2> maps{coordinates + field[0], coordinates + field[1]};
    while (std::min(minimum_jacobian(maps[0]), minimum_jacobian(maps[1])) < .62f) {
        for (size_t i = 0; i < field.size(); ++i) {
            field[i] *= .65f;
            maps[i] = coordinates + field[i];
        }
    }
    std::array<cv::Mat, 2> proposals;
    for (size_t i = 0; i < proposals.size(); ++i)
        cv::remap(seed[i], proposals[i], maps[i], {}, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);

    for (int y = 0; y < side; ++y) {
        const auto* a = seed[0].ptr<cv::Vec3b>(y);
        const auto* b = seed[1].ptr<cv::Vec3b>(y);
        auto* p = proposals[0].ptr<cv::Vec3b>(y);
        auto* q = proposals[1].ptr<cv::Vec3b>(y);
        for (int x = 0; x < side; ++x) {
            for (int c = 0; c < 3; ++c) {
                const int start = a[x][c], end = b[x][c];
                const int shift = cvRound(.5 * ((p[x][c] - start) - (q[x][c] - end)));
                const int valid = std::clamp(shift, std::max(-start, end - 255), std::min(255 - start, end));
                p[x][c] = static_cast<unsigned char>(start + valid);
                q[x][c] = static_cast<unsigned char>(end - valid);
            }
        }
    }
    return proposals;
}

} // namespace

DiscreteExposure enumerate_local_exposures(const cv::Mat& observation, const ExposurePhases& fixed,
                                            const ExposurePhases& shifted, std::span<const cv::Point2f> observed,
                                            std::span<const cv::Point2f> anchor) {
    const auto valid = [](const cv::Mat& image) {
        return image.type() == CV_8UC3 && image.size() == cv::Size(side, side);
    };
    if (!valid(observation) || !std::all_of(fixed.begin(), fixed.end(), valid) ||
        !std::all_of(shifted.begin(), shifted.end(), valid))
        throw std::invalid_argument("Expected nine 512x512 RGB8 images");

    const auto masks = translated_face_masks(observed, anchor);
    std::array<cv::Mat, 4> small;
    for (size_t p = 0; p < masks.size(); ++p)
        cv::resize(masks[p], small[p], {evidence_side, evidence_side}, 0, 0, cv::INTER_AREA);
    const auto raw = luminance(observation);
    DiscreteExposure output;
    for (size_t p = 0; p < pairs.size(); ++p) {
        const auto [i, j] = pairs[p];
        const std::array lhs{fixed[i], fixed[j]};
        const std::array rhs{shifted[i], shifted[j]};
        cv::Mat fixed_sum, shifted_sum;
        cv::add(lhs[0], lhs[1], fixed_sum, {}, CV_16U);
        cv::add(rhs[0], rhs[1], shifted_sum, {}, CV_16U);
        if (cv::norm(fixed_sum, shifted_sum, cv::NORM_INF) != 0.)
            throw std::invalid_argument("Paired exposures must conserve the same RGB channel sums");
        output.evidence[p] = votes(raw, {luminance(lhs[0]), luminance(lhs[1])},
                                   {luminance(rhs[0]), luminance(rhs[1])}, small);
        for (size_t k = 0; k < output.patterns.size(); ++k) {
            auto& weights = output.weights[k][p];
            weights = resolve(output.evidence[p], output.patterns[k]);
            auto frames = compose(lhs, rhs[0], masks, weights);
            output.alternatives[k][i] = std::move(frames[0]);
            output.alternatives[k][j] = std::move(frames[1]);
        }
    }
    return output;
}

DiscreteExposure generate_local_exposures(const cv::Mat& observation, const ExposurePhases& seeds,
                                          std::span<const cv::Point2f> observed, std::span<const cv::Point2f> anchor,
                                          const RegionResponses& motion_caps) {
    for (const auto& seed : seeds) {
        if (seed.type() != CV_8UC3 || seed.size() != cv::Size(side, side))
            throw std::invalid_argument("Expected four 512x512 RGB8 exposure seeds");
    }
    for (const auto cap : motion_caps) {
        if (!std::isfinite(cap) || cap <= 0.f || cap > 32.f)
            throw std::invalid_argument("Regional motion caps must be positive and at most 32 pixels");
    }
    const auto canonical = canonical_face_masks();
    const auto translated = translated_face_masks(observed, anchor);
    const auto compact_grid = pixel_coordinates(evidence_side);
    const auto sensor_grid = pixel_coordinates(side);
    auto flow = cv::DISOpticalFlow::create(cv::DISOpticalFlow::PRESET_FAST);
    flow->setGradientDescentIterations(18);
    flow->setVariationalRefinementIterations(2);
    ExposurePhases fixed, shifted;
    for (const auto& [i, j] : pairs) {
        const auto first = flow_gray(seeds[i]);
        const auto second = flow_gray(seeds[j]);
        cv::Mat forward, backward;
        flow->calc(first, second, forward);
        flow->calc(second, first, backward);
        const std::array motion{reliable_motion(forward, backward, compact_grid),
                                reliable_motion(backward, forward, compact_grid)};
        const auto a = warped_pair({seeds[i], seeds[j]}, motion, canonical, motion_caps, sensor_grid);
        const auto b = warped_pair({seeds[i], seeds[j]}, motion, translated, motion_caps, sensor_grid);
        fixed[i] = a[0];
        fixed[j] = a[1];
        shifted[i] = b[0];
        shifted[j] = b[1];
    }
    return enumerate_local_exposures(observation, fixed, shifted, observed, anchor);
}

} // namespace portrait_selection
