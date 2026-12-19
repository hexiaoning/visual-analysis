#include "exposure_contrast.h"
#include "sharp_views.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace portrait_moments {
namespace {
using Complex = std::complex<double>;
const std::array<cv::Point, 4> centers{{{193, 240}, {319, 240}, {256, 305}, {256, 372}}};
constexpr std::array<double, 7> scales{.7, 1.3, 2.1, 3.5, 6., 10., 16.};

// Ridge fits on local gradient tensors from 70 training exposures (246
// reliable regions). Order is fixed by estimate() below. See evaluation 751.
constexpr std::array<double, 126> directionWeights{
    0.7068210040734, 0.5091089545850, 0.2372029443367, -0.1032438923432,
    -0.4413460813321, -0.4620372498046, -0.2762922424240, 0.2819280195297,
    0.2669138158383, 0.1062802296326, -0.2331392631147, -0.5545396114385,
    -0.3929506866938, -0.6595439345348, 0.08323883110343, 0.08493552764235,
    0.06548374401065, 0.002314476563510, -0.06134212185881, -0.1010605764103,
    -0.1202046565954, -0.05157647833082, -0.06297151272032, -0.04856012639110,
    -0.01309525893684, -0.01357873788538, -0.09439845541761, -0.09922353383328,
    0.2217269630797, 0.2008274880340, 0.1445735276396, 0.02516885865760,
    -0.08639812963504, -0.1292890167758, -0.1213676539099, -0.02827055309713,
    -0.05027871217840, -0.04581842037419, -0.02218450814201, -0.04163720339432,
    -0.1353022677682, -0.1105556938854, 0.3500181474481, 0.3333084392431,
    0.2772199251370, 0.1437012439974, 0.01049190506000, -0.06686923357037,
    -0.1067856338901, 0.04573680017007, 0.01549349022159, 0.02345600079698,
    0.06139032851207, 0.04723777115089, -0.09152167110122, -0.06295281787753,
    0.1914085094626, 0.2301148909525, 0.2545447417260, 0.2194634664010,
    0.1465759882014, -0.02314871293124, -0.2424193226293, 0.03344477192398,
    0.004441425914382, 0.04110082591033, 0.1387727594494, 0.1724348169815,
    -0.07510261720060, -0.1118920090352, -0.1207177725005, -0.005121147846230,
    0.1231044260192, 0.2186060949321, 0.2344877166305, -0.03722994275564,
    -0.4435140708150, -0.06605453043810, -0.07496878505256, 0.01285788905732,
    0.1951973868645, 0.2842255977135, -0.09697615745643, -0.1976796548836,
    -0.3923070460476, -0.2386182215121, -0.05509914605749, 0.1166630642372,
    0.2091450921893, 0.05841711240879, -0.1381212695220, -0.1371834731633,
    -0.1228063840668, 0.002454823630114, 0.2391730192507, 0.3917910097685,
    0.1129148835717, 0.2490239742508, 0.6608226991701, 0.6321904082804,
    0.5641318351687, 0.4522779996843, 0.2482802077555, 0.05779899136598,
    0.003040075439073, 0.2225399234155, 0.2992491248945, 0.3049174529714,
    0.2127435899271, 0.07270604958132, 0.07737071873464, 0.05614977234190,
    0.4634219888525, 0.4174050063077, 0.3304378843175, 0.1940204265684,
    -0.01650420991666, -0.1641952829008, -0.1560733991953, 0.07785403700153,
    0.1373071635961, 0.1270053144471, 0.02039708331018, -0.1222993176268,
    -0.08158310996342, -0.07892539889200,
};
constexpr std::array<double, 27> extentWeights{
    1.722058819685, 0.1507873512168, 0.6352517533764, 0.9789605407169,
    0.7666917828752, 0.2722743213316, -0.1118102093345, 0.3393990062575,
    0.3745273291815, 0.3398186852413, 0.1844400913197, -0.1520959932739,
    -0.1970747648673, -0.02306285410062, 0.003035157985595, 0.1303442169868,
    0.2001896125176, 0.1541817445688, -0.02072756533056, -0.006773857443737,
    0.3424992253808, 0.08375171832071, 0.08815745598570, 0.1428157837131,
    0.3205240868077, 0.4954101418787, 0.3965359764025,
};

Complex tensor(const cv::Mat& x, const cv::Mat& y) {
    const double xx = x.dot(x), yy = y.dot(y), xy = x.dot(y);
    // The weak gradient axis is the hypothesized blur axis. Encode it
    // at twice its angle so that reversing the motion changes nothing.
    return Complex(yy - xx, -2. * xy) / (xx + yy + .0001 * x.total());
}

struct Patch {
    std::array<Complex, 14> axes{};
    std::array<double, 7> logPower{};

    void measure(size_t i, const cv::Mat& x, const cv::Mat& y) {
        cv::Mat power = x.mul(x) + y.mul(y), scale;
        const double mean = cv::mean(power)[0] + .001;
        cv::blur(power, scale, {21, 21});
        cv::sqrt(scale + .15 * mean, scale);
        logPower[i] = std::log(mean);
        axes[i] = tensor(x, y);
        axes[i + scales.size()] = tensor(x / scale, y / scale);
    }

    MotionAxis estimate() const {
        if (logPower[0] <= std::log(.00101))
            return {};
        std::array<double, 27> features{1.};
        for (size_t i = 1; i < scales.size(); ++i)
            features[i] = std::clamp(logPower[i] - logPower[i - 1], -3., 1.);
        for (size_t i = 0; i < axes.size(); ++i)
            features[7 + i] = std::abs(axes[i]);
        for (size_t i = 0; i < 6; ++i)
            features[21 + i] = std::abs(axes[i] - axes[i + 1]);
        double logExtent = 0.;
        for (size_t i = 0; i < features.size(); ++i)
            logExtent += extentWeights[i] * features[i];

        std::array<double, 9> context;
        std::copy_n(features.begin(), 7, context.begin());
        context[7] = std::abs(axes[1]);
        context[8] = std::abs(axes[3]);
        Complex z{};
        size_t n = 0;
        for (double gain : context)
            for (const auto& axis : axes)
                z += directionWeights[n++] * gain * axis;
        return {.5 * std::arg(z), 3. * std::expm1(std::clamp(logExtent, 0., 2.5)),
                3. * std::expm1(std::min(2.5, std::abs(z)))};
    }
};
}

std::array<MotionAxis, 4> motionAxes(const cv::Mat& raw) {
    if (raw.type() != CV_8UC3 || raw.size() != cv::Size(512, 512))
        throw std::invalid_argument("Motion axes require a 512x512 BGR portrait.");
    cv::Mat color, gray;
    raw.convertTo(color, CV_32F);
    cv::cvtColor(color, gray, cv::COLOR_BGR2GRAY);
    std::array<Patch, 4> patches;
    for (size_t i = 0; i < scales.size(); ++i) {
        cv::Mat y, dx, dy;
        cv::GaussianBlur(gray, y, {}, scales[i]);
        cv::Sobel(y, dx, CV_32F, 1, 0, 3, .125);
        cv::Sobel(y, dy, CV_32F, 0, 1, 3, .125);
        for (size_t j = 0; j < centers.size(); ++j) {
            const cv::Rect region(centers[j] - cv::Point(60, 60), cv::Size(120, 120));
            patches[j].measure(i, dx(region), dy(region));
        }
    }
    std::array<MotionAxis, 4> result;
    for (size_t i = 0; i < patches.size(); ++i)
        result[i] = patches[i].estimate();
    return result;
}

// Move the two existing estimates in opposite directions. An axis has no
// arrow of time. Infer ONE sign from the pair, not a separate sign at each
// eye, which can create inconsistent expressions.
std::vector<cv::Mat> transportExposure(const cv::Mat& raw, const std::vector<cv::Mat>& views) {
    if (raw.type() != CV_8UC3 || raw.size() != cv::Size(512, 512) || views.empty() || views.size() > 2)
        throw std::invalid_argument("Invalid exposure group.");
    for (const auto& p : views)
        if (p.size() != raw.size() || p.type() != raw.type())
            throw std::invalid_argument("Invalid exposure candidate.");
    if (views.size() == 1)
        return views;
    auto axes = motionAxes(raw);
    Complex global{};
    double length = 0.;
    std::array<Complex, 4> local;
    for (size_t i = 0; i < axes.size(); ++i) {
        local[i] = std::polar(std::log1p(axes[i].strength), 2. * axes[i].radians);
        global += .25 * local[i];
        length += .25 * axes[i].extentPixels;
    }
    if (std::abs(global) < 1.e-6)
        return views;
    const Complex center = std::polar(1., .5 * std::arg(global));
    std::array<cv::Vec2f, 4> velocity;
    for (size_t i = 0; i < axes.size(); ++i) {
        const Complex q = .66 * local[i] + .34 * global;
        Complex unit = std::sqrt(q / (std::abs(q) + 1.e-8));
        if (std::real(unit * std::conj(center)) < 0.)
            unit = -unit;
        const auto extent = .78 * axes[i].extentPixels + .22 * length;
        const auto v = unit * std::min(50., extent * std::clamp(.65 + .4 * std::abs(q), .65, 1.5));
        velocity[i] = {static_cast<float>(v.real()), static_cast<float>(v.imag())};
    }
    auto gray = [](const cv::Mat& p) {
        cv::Mat color, plane;
        p.convertTo(color, CV_32F);
        cv::cvtColor(color, plane, cv::COLOR_BGR2GRAY);
        return plane;
    };
    cv::Mat y, dx, dy;
    cv::GaussianBlur(gray(raw), y, {}, 1.4);
    cv::Sobel(y, dx, CV_32F, 1, 0, 3, .125);
    cv::Sobel(y, dy, CV_32F, 0, 1, 3, .125);
    const cv::Mat delta = gray(views[1]) - gray(views[0]);
    cv::Mat displacement(y.size(), CV_32FC2);
    const cv::Rect face(134, 180, 242, 219);
    double agreement = 0.;
    for (int r = 0; r < y.rows; ++r) {
        for (int c = 0; c < y.cols; ++c) {
            float total = .015f;
            cv::Vec2f vector(0.f, 0.f);
            for (size_t j = 0; j < centers.size(); ++j) {
                const float a = (c - centers[j].x) / 56.f;
                const float b = (r - centers[j].y) / 43.f;
                const float w = std::exp(-.5f * (a*a + b*b));
                total += w;
                vector += w * velocity[j];
            }
            vector *= 1.f / total;
            displacement.at<cv::Vec2f>(r,c) = vector;
            if (face.contains(cv::Point(c, r)))
                agreement += delta.at<float>(r,c) * (vector[0] * dx.at<float>(r,c) + vector[1] * dy.at<float>(r,c));
        }
    }
    std::vector<cv::Mat> result(2);
    cv::Mat map(y.size(), CV_32FC2);
    for (int i = 0; i < 2; ++i) {
        const float t = (i == 0 ? -1.f : 1.f) * (agreement >= 0. ? .056f : -.056f);
        for (int r = 0; r < y.rows; ++r)
            for (int c = 0; c < y.cols; ++c)
                map.at<cv::Vec2f>(r,c) = cv::Vec2f(float(c), float(r)) + t * displacement.at<cv::Vec2f>(r,c);
        cv::remap(views[i], result[i], map, cv::noArray(), cv::INTER_CUBIC, cv::BORDER_REFLECT_101);
    }
    std::array<double, 4> changes;
    return changedRegions(result[0], result[1], changes) ? result : views;
}
}