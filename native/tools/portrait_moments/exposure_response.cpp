#include "exposure_contrast.h"
#include "sharp_views.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <stdexcept>

namespace portrait_moments {
namespace {
using cv::Mat;
using Bands = std::array<Mat, 4>;

// Regression on 70 paired training exposures. Each row predicts one
// spatial band. The predictor order is defined by basis and levels below.
constexpr float direction[4][13] = {
    {-2.250805071e-2f, 1.294651173e-1f, -8.903783964e-3f, 5.706985949e-4f,
     -9.017531550e-4f, 6.191491889e-2f, 6.220521346e-2f, 1.148725165e-2f,
     5.443420556e-2f, 6.318575782e-2f, 2.852322871e-1f, -3.565887255e-2f,
     7.249484918e-2f},
    {3.915856172e-2f, 1.332763587e-1f, -2.129890264e-2f, 1.933996881e-3f,
     -1.621224945e-2f, 6.276835034e-3f, 1.375089429e-1f, 1.583053920e-2f,
     -1.859453861e-2f, 1.411601742e-1f, 2.480863642e-1f, 5.978496720e-2f,
     6.889743022e-2f},
    {2.810868868e-1f, 2.544888187e-1f, -5.170104984e-2f, 1.776408502e-3f,
     1.535418727e-2f, -6.951788030e-2f, -2.326714590e-2f, 1.108085515e-1f,
     -1.264818722e-2f, 9.032013856e-2f, 1.942882497e-1f, 1.727780837e-2f,
     9.172802963e-2f},
    {6.088538172e-1f, 2.937915661e-1f, -5.652699421e-2f, -3.357423254e-3f,
     -7.686792905e-3f, 4.344726875e-2f, -1.397377108e-1f, -1.529678624e-2f,
     2.265512156e-2f, 1.622307656e-3f, 1.223083190e-1f, -2.137384067e-2f,
     9.060009916e-2f}
};

constexpr float gain[4][10] = {
    {-3.869976494e-2f, -2.086002539e-1f, -9.992882585e-2f, -1.420236712e-1f,
     -1.834708539e-3f, 6.066148966e-2f, 2.348185939e-1f, 1.393930408e-1f,
     5.314109773e-2f, -3.589110312e-2f},
    {2.895303710e-2f, -1.727313037e-1f, -1.122646340e-1f, -1.131385057e-1f,
     -3.371699503e-3f, -9.618395707e-2f, 1.656021736e-1f, 2.009861290e-1f,
     9.736233692e-3f, 3.461117966e-2f},
    {-3.326891643e-2f, 2.331118456e-2f, -1.505616047e-1f, -1.693083874e-2f,
     -6.238613161e-2f, 7.292369380e-3f, -2.702172370e-2f, 1.448412383e-1f,
     -1.939769228e-2f, 2.204343152e-2f},
    {-5.345922691e-2f, 6.251870645e-2f, -7.783004126e-2f, -1.162290811e-2f,
     -7.294144793e-2f, 3.524389910e-2f, 1.817269521e-3f, 6.661575475e-3f,
     6.267876142e-3f, 5.695933931e-2f}
};

Mat smooth(const Mat& x, double sigma) {
    Mat out;
    cv::GaussianBlur(x, out, {}, sigma);
    return out;
}

Bands splitBands(const Mat& y) {
    const double scales[] = {1.3, 2.7, 5.4, 10.8};
    Bands result;
    auto prev = smooth(y, .60);
    for (size_t i = 0; i < result.size(); ++i) {
        auto next = smooth(y, scales[i]);
        result[i] = prev - next;
        prev = next;
    }
    return result;
}

Mat magnitude(const Mat& x) {
    Mat result;
    cv::boxFilter(x.mul(x), result, -1, {31, 31});
    cv::sqrt(result + .20, result);
    return result;
}

Mat luma(const Mat& pic) {
    Mat f, y;
    pic.convertTo(f, CV_32F);
    cv::cvtColor(f, y, cv::COLOR_BGR2GRAY);
    return y;
}

double detail(const Mat& y) {
    Mat edges = smooth(y, .65) - smooth(y, 2.2);
    cv::Scalar mean, stddev;
    cv::meanStdDev(edges(cv::Rect(134, 180, 242, 219)), mean, stddev);
    return stddev[0];
}

template<size_t N>
Mat linear(const std::array<Mat, N>& features, const float (&weights)[N]) {
    Mat result = Mat::zeros(features[0].size(), CV_32F);
    for (size_t i = 0; i < N; ++i)
        cv::scaleAdd(features[i], weights[i], result, result);
    return result;
}

// Estimate one shared luminance residual. Using the mean of the endpoints
// makes the result invariant to the (unobserved) shutter direction.
Mat response(const Mat& raw, const Mat& middle) {
    Mat f;
    raw.convertTo(f, CV_32F);
    std::array<Mat, 3> bgr;
    cv::split(f, bgr.data());
    const auto observed = luma(raw);
    const auto x = splitBands(observed), y = splitBands(middle);
    const auto red = splitBands(bgr[2] - bgr[1]), blue = splitBands(bgr[0] - bgr[1]);
    Bands before, after, power, normalized;
    std::array<Mat, 10> levels;
    for (int i = 0; i < 4; ++i) {
        before[i] = magnitude(x[i]);
        after[i] = magnitude(y[i]);
        cv::log(before[i], levels[i]);
        cv::log(after[i], levels[i + 4]);
        Mat t = y[i] / (after[i] + .25);
        power[i] = cv::max(-9., cv::min(9., t.mul(cv::abs(t))));
        normalized[i] = y[i] / (after[i] + .1);
    }
    levels[8] = smooth(observed, 5.) / 100. - 1.;
    levels[9] = Mat::ones(raw.size(), CV_32F);
    constexpr float mix[] = {.75f, 1.f, .82f, .45f};
    Mat correction = Mat::zeros(raw.size(), CV_32F);
    for (int i = 0; i < 4; ++i) {
        Mat center = y[i] / after[i];
        std::array<Mat, 13> basis{
            x[i] / after[i], center, red[i] / after[i], blue[i] / after[i],
            normalized[0], normalized[1], normalized[2], normalized[3],
            power[1], power[2], center.mul(levels[i]),
            center.mul(levels[i + 4] - levels[i]), center.mul(levels[8])
        };
        basis[4 + i] = power[i];
        if (i > 0)
            basis[8] = Mat(x[i - 1] / before[i - 1]);
        if (i < 3)
            basis[9] = Mat(x[i + 1] / before[i + 1]);
        Mat projected = linear(basis, direction[i]).mul(after[i]);
        Mat ratio;
        cv::exp(cv::max(-.45, cv::min(.65, linear(levels, gain[i]))), ratio);
        Mat scale = cv::max(.65, cv::min(2.6, after[i].mul(ratio) / magnitude(projected)));
        Mat diff = projected.mul(scale) - y[i];
        Mat limit = 2. * after[i];
        cv::min(limit, diff, diff);
        cv::max(-limit, diff, diff);
        correction += mix[i] * diff;
    }
    return cv::max(-28., cv::min(28., .72 * correction));
}
}

std::vector<cv::Mat> calibrateExposure(const cv::Mat& raw, const std::vector<cv::Mat>& views) {
    if (raw.type() != CV_8UC3 || raw.size() != cv::Size(512, 512) || views.empty() || views.size() > 2)
        throw std::invalid_argument("Expected an aligned exposure with one or two views.");
    for (const auto& v : views)
        if (v.size() != raw.size() || v.type() != raw.type())
            throw std::invalid_argument("Incompatible exposure view.");
    Mat middle = luma(views.front());
    if (views.size() == 2)
        middle = .5 * (middle + luma(views.back()));
    Mat shift;
    cv::cvtColor(response(raw, middle), shift, cv::COLOR_GRAY2BGR);
    std::vector<Mat> trial(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        cv::add(views[i], shift, trial[i], cv::noArray(), CV_8U);
        if (detail(luma(trial[i])) < .875 * std::max(.001, detail(luma(views[i]))))
            return views;
    }
    std::array<double, 4> fine;
    if (trial.size() == 2 && !changedRegions(trial[0], trial[1], fine))
        return views;
    return trial;
}
}
