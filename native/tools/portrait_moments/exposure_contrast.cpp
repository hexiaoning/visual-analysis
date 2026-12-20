#include "exposure_contrast.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace portrait_moments {
namespace {
// Log-energy correction, four spatial bands. Fitted on 70 separate RB2V-Face
// training exposures. Rows correspond to the feature list in fuseContrast.
constexpr float weights[19][4] = {
    {3.552118316e-2f, 2.145893574e-1f, -7.358560804e-3f, -1.916888654e-1f},
    {-1.927972734e-1f, -4.996012449e-1f, -2.338000387e-1f, 9.386847913e-2f},
    {2.777642310e-1f, 2.858164907e-1f, -1.178848296e-1f, 1.087500434e-2f},
    {2.521475554e-1f, 5.046879649e-1f, 5.615083575e-1f, 1.348367035e-1f},
    {2.762210369e-1f, 6.015920639e-1f, 2.365406156e-1f, -1.864496320e-1f},
    {-5.095385760e-2f, -6.884605438e-2f, 1.416639686e-1f, -6.949286908e-2f},
    {-1.091604009e-1f, -2.151575685e-1f, -1.695247889e-1f, 1.179379877e-2f},
    {-3.100734651e-1f, -4.564865232e-1f, -3.860137761e-1f, -1.643319577e-1f},
    {3.194709122e-2f, 1.101540029e-2f, -4.396913201e-2f, -1.199106798e-1f},
    {6.773964502e-3f, 4.140604287e-2f, 1.482613087e-1f, 2.676928639e-1f},
    {8.948712051e-2f, 7.943225652e-2f, 2.166814543e-2f, -2.158895135e-2f},
    {-3.150301799e-2f, -2.419400588e-2f, 4.774814099e-2f, 1.470364034e-1f},
    {-2.612546273e-2f, -8.865026385e-2f, -2.111486495e-1f, -2.947947383e-1f},
    {1.257953141e-2f, -2.287228592e-2f, -4.012534046e-4f, 8.739750087e-2f},
    {-1.035936363e-2f, 1.113361679e-3f, -2.024844475e-2f, -7.519918680e-2f},
    {-6.704375893e-2f, -8.994508535e-2f, 3.020877484e-3f, 7.031296194e-2f},
    {1.206459384e-2f, 2.159841545e-2f, 2.877642214e-2f, 2.397205681e-2f},
    {-1.473286003e-1f, -1.873199791e-1f, -4.540763423e-2f, 1.006866992e-1f},
    {1.961529553e-1f, 3.536420763e-1f, 1.497922093e-1f, -1.346906275e-1f}
};

cv::Mat smooth(const cv::Mat& x, double sigma) {
    cv::Mat result;
    cv::GaussianBlur(x, result, {}, sigma);
    return result;
}

cv::Mat pool(const cv::Mat& x, int size) {
    cv::Mat result;
    cv::boxFilter(x, result, -1, {size, size});
    return result;
}

cv::Mat gray(const cv::Mat& image, bool round = false) {
    cv::Mat tmp, result;
    if (round) {
        cv::cvtColor(image, tmp, cv::COLOR_BGR2GRAY);
        tmp.convertTo(result, CV_32F);
    } else {
        image.convertTo(tmp, CV_32F);
        cv::cvtColor(tmp, result, cv::COLOR_BGR2GRAY);
    }
    return result;
}

cv::Mat expand(const cv::Mat& x) {
    cv::Mat result;
    cv::resize(x, result, {512, 512}, 0, 0, cv::INTER_CUBIC);
    return result;
}

cv::Mat addLight(const cv::Mat& raw, const cv::Mat& delta, float limit) {
    cv::Mat out(raw.size(), raw.type());
    for (int i = 0; i < raw.rows; ++i) {
        const auto* input = raw.ptr<cv::Vec3b>(i);
        auto* result = out.ptr<cv::Vec3b>(i);
        const auto* shift = delta.ptr<float>(i);
        for (int j = 0; j < raw.cols; ++j) {
            const float change = std::clamp(shift[j], -limit, limit);
            for (int c = 0; c < 3; ++c)
                result[j][c] = cv::saturate_cast<uchar>(input[j][c] + change);
        }
    }
    return out;
}

void validate(const cv::Mat& raw, const Changes& v) {
    if (raw.type() != CV_8UC3 || raw.size() != cv::Size(512, 512))
        throw std::invalid_argument("Expected a 512x512 BGR exposure.");
    for (const auto& p : v)
        if (p.type() != CV_32FC1 || p.size() != cv::Size(192, 192) || !cv::checkRange(p, true, nullptr, -1024., 1024.))
            throw std::invalid_argument("Invalid exposure change.");
}

Changes bands(const cv::Mat& y) {
    const auto a = smooth(y, .65), b = smooth(y, 1.35), c = smooth(y, 2.7);
    return {y-a, a-b, b-c, c-smooth(y, 5.4)};
}

cv::Mat energy(const cv::Mat& band) {
    cv::Mat e;
    cv::log(pool(band.mul(band), 31)+.25, e);
    return .5*e;
}

cv::Mat coherence(const cv::Mat& y) {
    cv::Mat x, z, amplitude;
    auto low = smooth(y, 1.);
    cv::Sobel(low, x, -1, 0, 1, 3, .125);
    cv::Sobel(low, z, -1, 1, 0, 3, .125);
    auto a = pool(x.mul(x), 31), b = pool(z.mul(z), 31), c = pool(x.mul(z), 31);
    cv::magnitude(a-b, 2.*c, amplitude);
    return amplitude/(1.+a+b);
}

cv::Mat observedEdges(const cv::Mat& image) {
    auto y = gray(image, true);
    return smooth(y, .8)-smooth(y, 3.5);
}

cv::Mat disagreement(const cv::Mat& x, const cv::Mat& xx, const cv::Mat& candidate) {
    auto y = observedEdges(candidate);
    auto xy = pool(x.mul(y), 23), yy = pool(y.mul(y), 23);
    cv::Mat gain = cv::min(2.5, cv::max(1., xy/(xx+.01)));
    return cv::max(0., yy-2.*gain.mul(xy)+gain.mul(gain).mul(xx));
}

// Estimate the asymmetry of the brightness profile normal to a contour.
// A rising ramp is sampled further out on its bright side and further in
// on its dark side. Do not transport samples across a local maximum.
cv::Mat profileChange(const cv::Mat& y, double scale) {
    const auto g = smooth(y, .54*scale);
    cv::Mat dx, dy, power, u, v;
    cv::Sobel(g, dx, -1, 1, 0, 3, .125);
    cv::Sobel(g, dy, -1, 0, 1, 3, .125);
    cv::magnitude(dx, dy, power);
    cv::divide(scale*dx, power+.05, u);
    cv::divide(scale*dy, power+.05, v);
    auto sample = [&](const cv::Mat& source, const cv::Mat& step) {
        cv::Mat map(y.size(), CV_32FC2), result;
        for (int row = 0; row < y.rows; ++row) {
            auto* target = map.ptr<cv::Vec2f>(row);
            const auto* a = u.ptr<float>(row);
            const auto* b = v.ptr<float>(row);
            const auto* weight = step.ptr<float>(row);
            for (int col = 0; col < y.cols; ++col)
                target[col] = cv::Vec2f(col + weight[col]*a[col], row + weight[col]*b[col]);
        }
        cv::remap(source, result, map, cv::noArray(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        return result;
    };
    const auto unit = cv::Mat::ones(y.size(), CV_32F);
    const auto high = sample(g, unit), low = sample(g, -unit);
    cv::Mat lower = g-low, upper = high-g, span = cv::abs(high-low);
    cv::Mat monotone = cv::min(1., cv::max(0., cv::min(lower, upper)/(.5+.15*span)));
    cv::Mat amount = cv::min(.78, cv::max(-.78, 1.65*(lower-upper)/(span+1.)));
    return sample(y, amount.mul(monotone))-y;
}

cv::Mat localRms(const cv::Mat& x) {
    cv::Mat result;
    cv::sqrt(pool(x.mul(x), 21)+.5, result);
    return result;
}

}

cv::Mat refineProfiles(const cv::Mat& raw, const cv::Mat& view, float amount) {
    if (raw.size() != cv::Size(512,512) || raw.type() != CV_8UC3 ||
        raw.size() != view.size() || raw.type() != view.type() ||
        !std::isfinite(amount) || amount < 0.f || amount > 1.8f)
        throw std::invalid_argument("Invalid edge profile input.");
    if (amount == 0.f)
        return view.clone();
    auto y = gray(view), observed = gray(raw);
    cv::Mat fine = smooth(y,.75)-smooth(y,2.2), wide = smooth(y,1.6)-smooth(y,5.6);
    cv::Mat weight = cv::min(1., cv::max(.22, 1.4-localRms(fine)/localRms(wide)));
    cv::Mat delta = weight.mul(.95*profileChange(y,2.1)+.75*profileChange(y,4.6));
    delta -= .85*smooth(delta,3.);
    // Only boost detail where the long exposure supports the same contrast.
    cv::Mat a = smooth(y,.65)-smooth(y,3.), b = smooth(observed,1.)-smooth(observed,4.);
    cv::Mat support = cv::min(1., cv::max(0., pool(a.mul(b),21)/localRms(a).mul(localRms(b))));
    return addLight(view, amount*(delta+.40*a.mul(support)), 33.f);
}

static Changes inferPlane(const cv::Mat& plane, ov::InferRequest& request, bool scaled) {
    auto input = request.get_input_tensor();
    if (input.get_shape() != ov::Shape{1, 1, 192, 192} || input.get_element_type() != ov::element::f32)
        throw std::invalid_argument("Invalid exposure input tensor.");
    std::array<Changes, 4> views;
    for (int view = 0; view < 4; ++view) {
        cv::Mat target(192, 192, CV_32F, input.data<float>());
        if (view & 2) cv::transpose(plane, target);
        else plane.copyTo(target);
        if (view & 1) cv::flip(target, target, 1);
        request.infer();
        auto output = request.get_output_tensor();
        if (output.get_shape() != ov::Shape{1, 4, 192, 192} || output.get_element_type() != ov::element::f32)
            throw std::invalid_argument("Invalid exposure output tensor.");
        for (int i = 0; i < 4; ++i) {
            auto& result = views[view][i];
            cv::Mat(192, 192, CV_32F, output.data<float>()+i*192*192).copyTo(result);
            if (view & 1) cv::flip(result, result, 1);
            if (view & 2) cv::transpose(result, result);
            if (!cv::checkRange(result, true, nullptr, -3., 4.))
                throw std::runtime_error("Non-finite or out-of-range exposure prediction.");
        }
    }
    // A single exposure cannot determine the arrow of time. Align all four
    // decodes to a shared direction, fixing one decode to break the symmetry (last on the compressed grid).
    double best = -1.;
    int winner = 0;
    for (int mask = 0; mask < 8; ++mask) {
        double score = 0.;
        for (int i = 0; i < 2; ++i)
            for (int y = scaled ? 60 : 52; y < (scaled ? 148 : 158); y += scaled ? 1 : 2)
                for (int x = scaled ? 51 : 40; x < (scaled ? 141 : 152); x += scaled ? 1 : 2) {
                    double d = 0.;
                    for (int j = 0; j < 4; ++j) {
                        const auto& v = views[j];
                        d += ((mask & (scaled ? 1 << j : 8 >> j)) ? -1. : 1.) *
                             (v[i].at<float>(y,x)-v[3-i].at<float>(y,x));
                    }
                    score += d*d;
                }
        if (score > best) { best = score; winner = mask; }
    }
    Changes v;
    for (int i = 0; i < 4; ++i) {
        cv::Mat sum = cv::Mat::zeros(plane.size(), CV_32F);
        for (int j = 0; j < 4; ++j)
            sum += views[j][winner & (scaled ? 1 << j : 8 >> j) ? 3-i : i];
        v[i] = 255.*(.25*sum-plane);
    }
    return v;
}

Changes inferChanges(const cv::Mat& raw, ov::InferRequest& request) {
    if (raw.type() != CV_8UC3 || raw.size() != cv::Size(512, 512))
        throw std::invalid_argument("Expected a 512x512 BGR exposure.");
    cv::Mat thumb;
    cv::resize(raw, thumb, {192, 192}, 0, 0, cv::INTER_AREA);
    cv::Mat plane = gray(thumb)/255.;
    return inferPlane(plane,request,false);
}

namespace {
struct ComponentFields {
    cv::Mat correction, drift;
};

ComponentFields computeComponent(const cv::Mat& raw, ov::InferRequest& request, bool compressed) {
    using namespace cv;
    if (raw.type() != CV_8UC3 || raw.size() != Size(512, 512))
        throw std::invalid_argument("Expected a 512x512 BGR exposure.");
    const Mat y = gray(raw), sm = smooth(y, 2.3);
    Mat dx, dy;
    Sobel(sm,dx,-1,1,0,3,.125);
    Sobel(sm,dy,-1,0,1,3,.125);
    double cross = 0., difference = 0.;
    for (int j = 186; j < 411; ++j) {
        for (int i = 130; i < 382; ++i) {
            const double x = dx.at<float>(j,i), v = dy.at<float>(j,i);
            const double weight = 1./std::sqrt(1.+x*x+v*v);
            cross += 2.*x*v*weight;
            difference += (x*x-v*v)*weight;
        }
    }
    const double angle = .5*(std::atan2(cross,difference)+CV_PI);
    const double u = compressed ? .39 : .56, v = compressed ? .68 : .96;
    const double x = std::cos(angle), z = std::sin(angle);
    const double a = .375*(v+(u-v)*x*x), b = .375*(u-v)*x*z, c = .375*(v+(u-v)*z*z);
    const Matx23d affine(a,b,95.5-255.5*(a+b), b,c,95.5-255.5*(b+c));

    // Contrast compensation must also be undone in the residual, otherwise
    // shadows darken with every change of scale.
    const Mat low = smooth(y,.52/(u*.375)), high = low-smooth(low,23.);
    Mat strength;
    cv::sqrt(pool(high.mul(high),51)+16.,strength);
    const Mat gain = 1. + (compressed ? 1.2 : 1.6)*cv::min(1.,cv::max(.5,18./strength));
    Mat plane;
    warpAffine(low+high.mul(gain-1.),plane,affine,Size(192,192),INTER_CUBIC,BORDER_REFLECT_101);
    const auto steps = inferPlane(plane/255.,request,true);
    auto restore = [&](const Mat& field) -> Mat {
        Mat full;
        warpAffine(field,full,affine,y.size(),INTER_CUBIC|WARP_INVERSE_MAP,BORDER_REFLECT_101);
        return full/gain;
    };
    const Mat middle = restore(.5*(steps[1]+steps[2]));
    const Mat drift = restore(.5*(steps[3]-steps[0]));
    const Mat base = y+1.55*middle, mid = smooth(base,2.55);
    const Mat detail = smooth(base,.8)-mid, broad = mid-smooth(base,6.4);
    Mat ratio;
    cv::sqrt((pool(broad.mul(broad),29)+.60)/(pool(detail.mul(detail),29)+.20),ratio);
    const Mat boost = cv::max(.05,cv::min(1.9,.62*ratio-.28));
    const Mat correction = 1.55*middle+boost.mul(detail)+.32*broad;
    return {correction,drift};
}
} // namespace

std::array<cv::Mat,2> componentPair(const cv::Mat& raw, ov::InferRequest& request) {
    const auto fields = computeComponent(raw,request,true);
    return {addLight(raw,fields.correction-.95*fields.drift,60.f),
            addLight(raw,fields.correction+.95*fields.drift,60.f)};
}

cv::Mat componentExposure(const cv::Mat& raw, ov::InferRequest& request, bool compressed) {
    const auto fields = computeComponent(raw,request,compressed);
    return addLight(raw,fields.correction-.95*fields.drift,60.f);
}

ComponentTrack componentTrack(const cv::Mat& raw, ov::InferRequest& request) {
    const auto fields = computeComponent(raw,request,true);
    return {addLight(raw,fields.correction,60.f),fields.drift};
}

cv::Mat middleView(const cv::Mat& raw, const Changes& v) {
    validate(raw, v);
    cv::Mat center = .25*(v[0]+v[1]+v[2]+v[3]);
    auto y = gray(raw);
    return addLight(raw, expand(1.5*center+1.8*(v[2]-center))+.375*(y-smooth(y, 1.25)), 80.f);
}

cv::Mat fuseContrast(const cv::Mat& raw, const Changes& v, const cv::Mat& middle) {
    validate(raw, v);
    if (middle.size() != raw.size() || middle.type() != raw.type())
        throw std::invalid_argument("Incompatible middle view.");
    auto y = gray(raw);
    auto mid = expand(.5*(v[1]+v[2]));
    auto speed = energy(expand(.5*(v[3]-v[0])));
    cv::Mat base = y+1.35*mid;
    auto restored = bands(base), original = bands(y);
    auto coh = coherence(base);
    auto fine = energy(restored[1]), broad = energy(restored[2]);
    const std::array<cv::Mat, 19> features{
        energy(restored[0]), fine, broad, energy(restored[3]),
        energy(original[0]), energy(original[1]), energy(original[2]), energy(original[3]),
        energy(mid), speed, smooth(y,5.)/128.-1., coh, coh.mul(speed), fine.mul(speed),
        broad.mul(speed), fine.mul(coh), speed.mul(speed), fine.mul(fine), cv::Mat::ones(y.size(), CV_32F)
    };
    cv::Mat total = 1.35*mid;
    for (int j = 0; j < 4; ++j) {
        cv::Mat logGain = cv::Mat::zeros(y.size(), CV_32F);
        for (size_t k = 0; k < features.size(); ++k)
            cv::scaleAdd(features[k], weights[k][j], logGain, logGain);
        cv::Mat gain;
        cv::exp(1.15*cv::min(1.25, cv::max(-1., logGain)), gain);
        gain = cv::min(3.5, cv::max(.90, gain))-1.;
        total += (j == 0 ? .20 : 1.)*restored[j].mul(gain);
    }
    const auto corrected = addLight(raw, total, 68.f);
    const auto x = observedEdges(raw), xx = pool(x.mul(x),23);
    const auto priorError = disagreement(x, xx, middle);
    const auto modelError = disagreement(x, xx, corrected);
    cv::Mat noise = .15+.04*xx;
    auto weight = smooth((priorError+noise)/(priorError+modelError+2.*noise), 3.);
    cv::Mat out;
    cv::blendLinear(corrected, middle, weight, 1.-weight, out);
    return out;
}
}
