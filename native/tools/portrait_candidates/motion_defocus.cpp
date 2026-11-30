#include "motion_defocus.h"
#include "box_motion.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace portrait_selection {
namespace {

class Camera {
public:
    Camera(cv::Size observed, const MotionDefocusOptions& options)
        : motion(observed, options.step, options.samples),
          radius(static_cast<int>(std::ceil(3. * options.sigma)),
                 static_cast<int>(std::ceil(3. * options.sigma_y.value_or(options.sigma)))) {
        if (motion.clear_size.width > std::numeric_limits<int>::max() - 2 * radius.x ||
            motion.clear_size.height > std::numeric_limits<int>::max() - 2 * radius.y)
            throw std::invalid_argument("Motion and defocus canvas is too large");
        region = cv::Rect(radius, motion.clear_size);
        size = {motion.clear_size.width + 2 * radius.x, motion.clear_size.height + 2 * radius.y};
        if (radius.x || radius.y) {
            kernel_x = axis_kernel(radius.x, options.sigma);
            kernel_y = axis_kernel(radius.y, options.sigma_y.value_or(options.sigma));
        }
    }

    cv::Mat forward(const cv::Mat& x) const {
        const cv::Mat filtered = convolve(x);
        auto region_on_sensor = motion.sensor + radius;
        cv::Mat prediction = cv::Mat::zeros(motion.sensor.size(), CV_32FC3);
        for (int i = 0; i < motion.samples; ++i, region_on_sensor += motion.step)
            prediction += filtered(region_on_sensor);
        prediction *= 1. / motion.samples;
        return prediction;
    }

    cv::Mat adjoint(const cv::Mat& y) const {
        auto region_on_sensor = motion.sensor + radius;
        cv::Mat accumulation = cv::Mat::zeros(size, CV_32FC3);
        for (int i = 0; i < motion.samples; ++i, region_on_sensor += motion.step)
            accumulation(region_on_sensor) += y;
        accumulation *= 1. / motion.samples;
        return convolve(accumulation);
    }

    BoxMotionCanvas motion;
    cv::Point radius;
    cv::Rect region;
    cv::Size size;

private:
    static cv::Mat axis_kernel(int radius, double sigma) {
        if (radius == 0)
            return cv::Mat::ones(1, 1, CV_32F);
        return cv::getGaussianKernel(2 * radius + 1, sigma, CV_32F);
    }

    cv::Mat convolve(const cv::Mat& x) const {
        if (kernel_x.empty())
            return x;
        cv::Mat out;
        cv::sepFilter2D(x, out, -1, kernel_x, kernel_y, {-1, -1}, 0., cv::BORDER_CONSTANT);
        return out;
    }

    cv::Mat kernel_x;
    cv::Mat kernel_y;
};

bool valid_sigma(double sigma) {
    return std::isfinite(sigma) && sigma >= 0. && sigma <= 10.;
}

void clamp_box(cv::Mat& image, const cv::Mat& lower, const cv::Mat& upper) {
    cv::max(image, lower, image);
    cv::min(image, upper, image);
}

double scalar_sum(const cv::Mat& input) {
    const auto sums = cv::sum(input);
    return sums[0] + sums[1] + sums[2];
}

double pointwise_lower_bound(const Camera& camera, const cv::Mat& target,
                             const cv::Mat& lower, const cv::Mat& upper) {
    cv::Mat lower_gap = camera.forward(lower) - target;
    cv::Mat upper_gap = target - camera.forward(upper);
    cv::max(lower_gap, upper_gap, lower_gap);
    cv::max(lower_gap, 0., lower_gap);
    return cv::norm(lower_gap, cv::NORM_INF);
}

double dual_bound(const cv::Mat& sensor_direction, const cv::Mat& adjoint, const cv::Mat& target,
                  const cv::Mat& lower, const cv::Mat& upper) {
    const double norm = cv::norm(sensor_direction, cv::NORM_L1);
    if (norm <= 1.e-8)
        return 0.;
    cv::Mat positive, negative;
    cv::max(adjoint, 0., positive);
    cv::min(adjoint, 0., negative);
    const cv::Mat extremum = positive.mul(lower) + negative.mul(upper);
    return (scalar_sum(extremum) - sensor_direction.dot(target)) / norm;
}

} // namespace

MotionDefocusResult project_motion_defocus(const cv::Mat& observed, const cv::Mat& guide,
                                          const MotionDefocusOptions& options) {
    if (observed.type() != CV_8UC3 || guide.type() != CV_8UC3 ||
        !valid_sigma(options.sigma) || !valid_sigma(options.sigma_y.value_or(options.sigma)) ||
        options.target_error < 0 || options.target_error > 255 ||
        options.guide_limit < 0 || options.guide_limit > 255 ||
        options.iterations < 1 || options.iterations > 1024)
        throw std::invalid_argument("Invalid motion and defocus projection parameters");
    const Camera camera(observed.size(), options);
    if (guide.size() != camera.motion.clear_size || (!options.initial.empty() &&
        (options.initial.size() != guide.size() || options.initial.type() != guide.type())))
        throw std::invalid_argument("The guide and initial image must match the clear motion canvas");
    const auto& mask = options.mask;
    if (!mask.empty()) {
        if (mask.type() != CV_8UC1 || mask.size() != guide.size() || !cv::countNonZero(mask) ||
            cv::countNonZero((mask != 0) & (mask != 255)))
            throw std::invalid_argument("A nonempty binary guide mask must match the clear motion canvas");
    }
    cv::Mat extended, target;
    cv::copyMakeBorder(guide, extended, camera.radius.y, camera.radius.y, camera.radius.x, camera.radius.x,
                       cv::BORDER_REFLECT_101);
    extended.convertTo(extended, CV_32F);
    observed.convertTo(target, CV_32F);
    cv::Mat lower = extended.clone(), upper = extended.clone();
    cv::Mat lo_region = lower(camera.region), hi_region = upper(camera.region);
    for (int y = 0; y < guide.rows; ++y) {
        auto* lo = lo_region.ptr<cv::Vec3f>(y);
        auto* hi = hi_region.ptr<cv::Vec3f>(y);
        for (int x = 0; x < guide.cols; ++x) {
            const auto sample = guide.at<cv::Vec3b>(y, x);
            const int limit = mask.empty() || mask.at<std::uint8_t>(y, x) != 0 ? options.guide_limit : 255;
            for (int c = 0; c < 3; ++c) {
                lo[x][c] = static_cast<float>(std::max(0, sample[c] - limit));
                hi[x][c] = static_cast<float>(std::min(255, sample[c] + limit));
            }
        }
    }

    cv::Mat current = extended.clone();
    if (!options.initial.empty()) {
        cv::Mat content = current(camera.region);
        options.initial.convertTo(content, CV_32F);
        clamp_box(current, lower, upper);
    }
    cv::Mat probe = current.clone();
    double momentum = 1.;
    double bound = pointwise_lower_bound(camera, target, lower, upper);
    constexpr double regularizer = .003;
    for (int i = 0; i < options.iterations; ++i) {
        const cv::Mat residual = camera.forward(probe) - target;
        cv::Mat clipped;
        cv::max(residual, -options.target_error, clipped);
        cv::min(clipped, options.target_error, clipped);
        const cv::Mat outside = residual - clipped;
        const cv::Mat gradient = camera.adjoint(outside);
        if (i % 12 == 0 || i + 1 == options.iterations)
            bound = std::max(bound, dual_bound(outside, gradient, target, lower, upper));
        cv::Mat next = probe - (gradient + regularizer * (probe - extended)) / (1. + regularizer);
        clamp_box(next, lower, upper);
        const double advance = (1. + std::sqrt(1. + 4. * momentum * momentum)) / 2.;
        probe = next + ((momentum - 1.) / advance) * (next - current);
        current = std::move(next);
        momentum = advance;
    }

    MotionDefocusResult result;
    result.step = camera.motion.step;
    result.portrait_region = camera.region;
    current.convertTo(result.canvas, CV_8U);
    cv::Mat saved;
    result.canvas.convertTo(saved, CV_32F);
    camera.forward(saved).convertTo(result.replay, CV_8U);
    result.measured_error = static_cast<int>(cv::norm(result.replay, observed, cv::NORM_INF));
    result.guide_error = static_cast<int>(cv::norm(result.canvas(camera.region), guide, cv::NORM_INF, mask));
    // The bound uses continuous responses. Allow byte rounding and floating-point filtering error.
    result.replay_lower_bound = std::max(0., bound - .55);
    if (result.guide_error > options.guide_limit || result.replay_lower_bound > result.measured_error + .005)
        throw std::logic_error("The motion and defocus projection failed its numerical checks");
    return result;
}

} // namespace portrait_selection
