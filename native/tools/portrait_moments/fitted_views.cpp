#include "exposure_contrast.h"
#include "structure_bank.h"
#include "gradient_correction.h"
#include "sharp_views.h"
#include "level_model.h"
#include "edge_model.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace portrait_moments {
namespace {
using namespace cv;

void requireFace(const Mat& image) {
    if (image.type() != CV_8UC3 || image.size() != Size(512, 512))
        throw std::invalid_argument("Expected an aligned BGR8 portrait.");
}

Mat smooth(const Mat& a, double s) {
    Mat b;
    GaussianBlur(a, b, {}, s);
    return b;
}

Mat cast(const Mat& a, int type) {
    Mat b;
    a.convertTo(b, type);
    return b;
}

Mat luma(const Mat& p) {
    Mat y;
    cvtColor(p, y, COLOR_BGR2GRAY);
    return y;
}

Mat color(const Mat& y) {
    Mat out;
    cvtColor(y, out, COLOR_GRAY2BGR);
    return out;
}

Mat clip(const Mat& x, double bound) {
    return cv::max(-bound, cv::min(bound, x));
}

double percentile(const Mat& p, double fraction) {
    Mat values = p.clone();
    auto first = values.ptr<float>(), end = first + values.total();
    const double pos = fraction * (values.total() - 1);
    auto it = first + static_cast<size_t>(pos);
    std::nth_element(first, it, end);
    return *it + (pos - std::floor(pos)) * (*std::min_element(it + 1, end) - *it);
}

// Normalize brightness before generation, including the red cast in a dark
// screen capture. Avoid inventing a second exposure by changing color alone.
Mat normalizedInput(const Mat& input, bool& redCast) {
    Mat x = cast(input, CV_32F), y = luma(x);
    Mat chroma = x - color(y);
    const Rect roi(147, 192, 218, 212);
    const auto avg = mean(x(roi));
    redCast = avg[2] - avg[1] > 26. && mean(y(roi))[0] < 110.;
    if (redCast) {
        Mat bgr[3], response;
        split(x, bgr);
        Mat red = (bgr[2] - .5 * (bgr[0] + bgr[1])) / 94.;
        cv::sqrt(cv::min(1., cv::max(0., red)), response);
        y = .40*y + .60*smooth(142.*response, 1.1);
    }
    const double lo = percentile(y(roi), .03), hi = percentile(y(roi), .97);
    const double gain = std::clamp(135./std::max(1., hi-lo), .78, 2.1);
    Mat base = gain*(y-.5*(lo+hi)) + 130.;
    base += clip(.35*(138.-smooth(base, 25.)), 32.);
    return cast(color(base) + clip(.24*chroma, 12.), CV_8U);
}

Mat prepare(const Mat& input, bool alternate) {
    bool ignored;
    Mat guide = normalizedInput(input, ignored);
    Mat f = cast(guide, CV_32F);
    if (alternate) {
        Mat x = cast(input, CV_32F);
        return cast(f + clip(.36*(x - color(luma(x))), 18.), CV_8U);
    }
    Mat v = luma(f), mid = smooth(v, 3.8);
    return cast(f + color(clip(.67*(smooth(v, 1.)-mid) + .48*(mid-smooth(v, 8.)), 25.)), CV_8U);
}

Mat normalizeBand(const Mat& a, double s) {
    Mat band = smooth(a, s) - smooth(a, 4*s), scale;
    cv::sqrt(smooth(band.mul(band), 3*s) + 6., scale);
    return band / scale;
}

// Solve a single smooth displacement field for both coordinates. Bound the
// total displacement, including low-contrast regions with weak gradients.
Mat correspondence(const Mat& target, const Mat& estimate, const Mat& grid) {
    Mat flow = Mat::zeros(target.size(), CV_32FC2);
    for (int s : {4, 2, 1}) {
        Mat a = normalizeBand(target, s), b = normalizeBand(estimate, s), u, w, data;
        Sobel(b, u, -1, 1, 0, 3, .125);
        Sobel(b, w, -1, 0, 1, 3, .125);
        merge(std::vector<Mat>{b, u, w}, data);
        auto avg = [s](const Mat& v) {
            Mat out;
            blur(v, out, Size(6*s+9, 6*s+9));
            return out;
        };
        for (int i = 0; i < (s == 1 ? 3 : 4); ++i) {
            Mat warped, planes[3];
            remap(data, warped, grid+flow, noArray(), INTER_CUBIC, BORDER_REFLECT_101);
            split(warped, planes);
            Mat e = a - planes[0], norm;
            cv::sqrt(1. + e.mul(e)/(.75*.75), norm);
            Mat dx = planes[1], dy = planes[2];
            Mat xx = avg(dx.mul(dx)/norm) + .0035/(s*s);
            Mat xy = avg(dx.mul(dy)/norm);
            Mat yy = avg(dy.mul(dy)/norm) + .0035/(s*s);
            Mat rx = avg(dx.mul(e)/norm), ry = avg(dy.mul(e)/norm);
            Mat det = xx.mul(yy) - xy.mul(xy);
            Mat stepX = (yy.mul(rx)-xy.mul(ry))/det;
            Mat stepY = (xx.mul(ry)-xy.mul(rx))/det;
            Mat length;
            magnitude(stepX, stepY, length);
            Mat scale = cv::min(1., s/(length+.01));
            Mat step;
            merge(std::vector<Mat>{stepX.mul(scale), stepY.mul(scale)}, step);
            flow = smooth(flow + .78*step, 1.6+.55*s);
            for (auto it = flow.begin<Vec2f>(); it != flow.end<Vec2f>(); ++it) {
                const auto value = *it;
                *it *= std::min(1.f, 17.f / (std::sqrt(value.dot(value))+.01f));
            }
        }
    }
    return flow;
}

double correlation(const Mat& a, const Mat& b, const Mat& mask = {}) {
    Mat u = a - mean(a, mask)[0], v = b - mean(b, mask)[0];
    if (!mask.empty()) {
        u.setTo(0., mask == 0);
        v.setTo(0., mask == 0);
    }
    return u.dot(v)/std::max(1e-6, std::sqrt(u.dot(u)*v.dot(v)));
}

double deviation(const Mat& p) {
    Scalar avg, sd;
    meanStdDev(p, avg, sd);
    return sd[0];
}

Mat band(const Mat& y, double a, double b) {
    return smooth(y, a)-smooth(y, b);
}

Mat faceMask(Size size) {
    Mat ellipse = Mat::zeros(size, CV_8U);
    for (int i = 0; i < size.height; ++i) {
        auto* row = ellipse.ptr<uchar>(i);
        for (int j = 0; j < size.width; ++j) {
            const double u = (j-256)/122., v = (i-306)/113.;
            row[j] = u*u + v*v < 1. ? 255 : 0;
        }
    }
    return ellipse;
}

bool localSupport(const Mat& a, const Mat& b, double& support, bool recordAll, double* weakest) {
    bool supported = true;
    const Rect regions[]{{139,209,108,62}, {265,209,108,62}, {208,271,96,76}, {181,336,150,74}};
    support = 0.;
    if (weakest) *weakest = 1.;
    for (const Rect& area : regions) {
        const double value = correlation(a(area), b(area));
        if (weakest) *weakest = std::min(*weakest, value);
        if (value < .75)
            supported = false;
        if (!recordAll && !supported)
            return false;
        support += .25*value;
    }
    return supported && support >= .85;
}

bool assess(const Mat& raw, SharpView& view, bool recordAll = false, double* weakest = nullptr) {
    Mat x = cast(luma(raw), CV_32F), y = cast(luma(view.image), CV_32F);
    Mat a = band(x, 4., 16.), b = band(y, 4., 16.);
    const bool supported = localSupport(a,b,view.support,recordAll,weakest);
    if (!recordAll && !supported) return false;
    view.detail = deviation(band(y,.65,2.2)(Rect(134,180,242,219)));
    if (!recordAll && view.detail < .85) return false;
    const Mat ellipse = faceMask(x.size());
    Mat target = band(luma(cast(raw, CV_32F)), 2., 12.);
    Mat guess = luma(cast(view.image, CV_32F));
    view.replay = -1.;
    for (int sigma = 0; sigma <= 10; ++sigma) {
        Mat observed = sigma ? smooth(guess, sigma) : guess;
        view.replay = std::max(view.replay, correlation(target, band(observed, 2., 12.), ellipse));
    }
    return supported && view.detail >= .85 && view.replay >= .90;
}
// Consecutive differences sum to the signal minus its coarse illumination.
struct Pyramid {
    std::array<Mat, 4> bands;
    Mat low;
    explicit Pyramid(const Mat& y) : low(y) {
        constexpr double scales[]{.7, 1.65, 3.8, 8.6};
        for (size_t i = 0; i < bands.size(); ++i) {
            Mat next = smooth(y, scales[i]);
            bands[i] = low - next;
            low = next;
        }
    }
};

Mat localMean(const Mat& x) {
    Mat out;
    blur(x, out, {45, 45});
    return out;
}

Mat strength(const Mat& x) {
    Mat out;
    cv::sqrt(cv::max(0., localMean(x.mul(x))) + .12, out);
    return out;
}

// Match the training order exactly. Pool statistics before applying the
// quadratic terms so the response describes a neighbourhood, not a pixel.
std::array<Mat, 4> predictLevels(const Mat& y) {
    const Pyramid p(y);
    std::array<Mat, 21> fields;
    size_t count = 0;
    auto add = [&](const Mat& z) { resize(z, fields.at(count++), {128,128}, 0,0,INTER_AREA); };
    auto addLog = [&](const Mat& x) {
        Mat logged;
        cv::log(strength(x), logged);
        add(logged);
    };
    for (const Mat& b : p.bands)
        addLog(b);
    addLog(p.low - smooth(p.low,12.));
    add(p.low / 180.);
    const std::array<Mat, 3> detail{p.bands[0]+p.bands[1], p.bands[2], p.bands[3]};
    for (const Mat& layer : detail) {
        Mat u,v,magnitude;
        Sobel(layer,u,-1,1,0,3,.125);
        Sobel(layer,v,-1,0,1,3,.125);
        Mat a = localMean(u.mul(u)), c = localMean(v.mul(v));
        Mat d = 2.*localMean(u.mul(v)), sum = a+c+.01;
        cv::magnitude(a-c,d,magnitude);
        add((a-c)/sum);
        add(d/sum);
        add(magnitude/sum);
        add(localMean(cv::abs(layer))/strength(layer));
    }
    for (size_t i = 1; i < p.bands.size(); ++i) {
        const Mat& a = p.bands[i-1];
        const Mat& b = p.bands[i];
        add(localMean(a.mul(b))/strength(a).mul(strength(b)));
    }
    CV_Assert(count == fields.size());
    std::array<Mat, 4> prediction;
    for (int i = 0; i < 4; ++i)
        prediction[i] = Mat(128,128,CV_32F,Scalar(level_model::weights[0][i]));
    for (size_t j = 0; j < count; ++j) {
        Mat x = clip((fields[j]-level_model::mean[j])/level_model::spread[j],3.);
        Mat square = x.mul(x);
        for (int i = 0; i < 4; ++i)
            prediction[i] += level_model::weights[1+j][i]*x + level_model::weights[22+j][i]*square;
    }
    for (Mat& z : prediction) {
        cv::exp(z,z);
        resize(z,z,y.size(),0,0,INTER_LINEAR);
    }
    return prediction;
}

Mat toneMatched(const Mat& raw, const Mat& aligned, const Mat& weight, const std::array<Mat,4>& levels) {
    bool redCast = false;
    Mat neutral = normalizedInput(raw, redCast);
    Mat source = cast(redCast ? neutral : raw, CV_32F);
    Pyramid observation(luma(source)), face(luma(cast(aligned,CV_32F)));
    const float amount[]{.90f,.86f,.75f,.63f}, floor[]{.75f,.66f,.54f,.45f};
    Mat residual = Mat::zeros(raw.size(),CV_32F);
    for (size_t j = 0; j < levels.size(); ++j) {
        Mat target;
        cv::sqrt(cv::max(.02,levels[j].mul(levels[j])-.12),target);
        double minGain = redCast ? std::max(.72f,floor[j]) : floor[j];
        Mat gain = cv::min(1.1,cv::max(minGain,target/strength(face.bands[j])));
        residual += amount[j]*(face.bands[j].mul(smooth(gain,4.))-observation.bands[j]);
    }
    residual += (redCast ? .62 : .28)*clip(face.low-observation.low,26.);
    Mat window = cv::min(1.,1.35*weight);
    return cast(source+color(window.mul(residual)),CV_8U);
}

// The direction of a recovered edge and its contrast are different
// predictions. A very sharp but displaced contour can have the right energy.
Mat edgeEstimate(size_t i, const Pyramid& observation, const Pyramid& shutter,
                 const Pyramid& generated) {
    const size_t neighbour = i < 3 ? i+1 : 2;
    const Mat a = observation.bands[i], b = shutter.bands[i], c = generated.bands[i];
    const Mat x = observation.bands[neighbour], y = shutter.bands[neighbour], z = generated.bands[neighbour];
    const Mat da = strength(a), db = strength(b), dc = strength(c);
    const Mat dx = strength(x), dy = strength(y), dz = strength(z);
    auto logRatio = [](const Mat& data) {
        Mat value;
        cv::log(data, value);
        return clip(value, 1.8);
    };
    auto coherence = [](const Mat& u, const Mat& v, const Mat& du, const Mat& dv) {
        return Mat(localMean(u.mul(v)) / du.mul(dv));
    };
    Mat logBase;
    cv::log(db, logBase);
    const std::array<Mat,11> features{
        Mat::ones(b.size(), CV_32F), cv::max(-2., cv::min(3., logBase)),
        logRatio(da / db), logRatio(dc / db),
        coherence(a,b,da,db), coherence(a,c,da,dc), coherence(b,c,db,dc),
        coherence(b,y,db,dy), coherence(c,z,dc,dz), coherence(y,z,dy,dz), coherence(x,y,dx,dy)
    };
    std::array<Mat,4> fitted;
    for (size_t column = 0; column < fitted.size(); ++column) {
        fitted[column] = Mat::zeros(b.size(), CV_32F);
        for (size_t row = 0; row < features.size(); ++row)
            scaleAdd(features[row], edgeCoefficients[i][row][column], fitted[column], fitted[column]);
    }
    const Mat phase = a.mul(fitted[0])/da + b.mul(fitted[1])/db + c.mul(fitted[2])/dc;
    Mat gain, expected, unit;
    cv::exp(cv::max(-.25, cv::min(.46, fitted[3])), gain);
    const Mat target = db.mul(gain);
    cv::sqrt(cv::max(.02, target.mul(target)-.12), expected);
    cv::sqrt(cv::max(.0025, localMean(phase.mul(phase))), unit);
    const Mat correction = phase.mul(expected)/cv::max(.10,unit) - b;
    const Mat limit = 2.5*db;
    const Mat weight = cv::min(1., cv::max(.15, unit/.16));
    return weight.mul(cv::min(limit, cv::max(-limit, correction)));
}


void faceGrid(Size size, Mat& grid, Mat& weight, bool light = false) {
    grid.create(size, CV_32FC2);
    weight.create(size, CV_32F);
    for (int i = 0; i < size.height; ++i) {
        auto* coords = grid.ptr<Vec2f>(i);
        auto* mask = weight.ptr<float>(i);
        for (int j = 0; j < size.width; ++j) {
            coords[j] = Vec2f(float(j), float(i));
            const float radius = light ? std::hypot((j-256)/143.f, (i-288)/144.f)
                                       : std::hypot((j-256)/150.f, (i-297)/145.f);
            const float t = std::clamp(((light ? 1.29f : 1.30f)-radius)/.32f, 0.f, 1.f);
            mask[j] = t*t*(3.f-2.f*t);
        }
    }
}

Mat project(const Mat& raw, const Mat& draft, const std::array<Mat,4>* levels) {
    requireFace(raw);
    requireFace(draft);
    Mat p = luma(cast(raw, CV_32F)), gray = luma(cast(draft, CV_32F));
    Mat grid, weight;
    faceGrid(raw.size(), grid, weight);
    Mat flow = correspondence(p, gray, grid);
    Mat fitted;
    if (levels) {
        remap(draft, fitted, grid + .85*smooth(flow,3.), noArray(), INTER_CUBIC, BORDER_REFLECT_101);
        return toneMatched(raw,fitted,weight,*levels);
    }
    remap(draft, fitted, grid + .88*smooth(flow,4.), noArray(), INTER_CUBIC, BORDER_REFLECT_101);
    Mat f = cast(fitted, CV_32F), y = luma(f);
    Rect roi(130,170,247,235);
    const double gain = std::clamp(deviation(y(roi))/std::max(1.,deviation(p(roi))), .7, 1.9);
    Mat z = (p-mean(p(roi))[0])*gain + mean(y(roi))[0];
    Mat delta = clip(smooth(z,5.)-smooth(y,5.),34.);
    return cast(f + color(.58*weight.mul(delta)), CV_8U);
}

} // namespace

// Transfer camera response to a decoded image, keeping the phase's
// chromaticity. Each stage is available for paired ablation tests.
std::array<Mat,3> photographStages(const Mat& phase,const Mat& draft) {
    requireFace(phase);
    requireFace(draft);
    const Rect region(134,180,242,219);
    const Mat f=cast(phase,CV_32F), y=luma(f), z=luma(cast(draft,CV_32F));
    auto paint=[&](const Mat& value) { return cast(f+color(value-y),CV_8U); };
    Scalar my,sy,mz,sz;
    meanStdDev(y(region),my,sy);
    meanStdDev(z(region),mz,sz);
    const double scale=std::clamp(sy[0]/std::max(sz[0],1.),.30,1.45);
    const Mat toned=my[0]+scale*(z-mz[0]);
    // Warp the decoder to broad observed structures. Average the flow
    // across each small feature so it cannot draw individual eyelids.
    Mat grid,weight,registered;
    faceGrid(phase.size(),grid,weight);
    const Mat flow=correspondence(y,z,grid);
    remap(toned,registered,grid+.78*smooth(flow,5.),noArray(),INTER_CUBIC,BORDER_REFLECT_101);
    // Estimate local contrast from wavelengths present in both inputs.
    // Don't let ringing or isolated highlight spikes set the gain.
    auto pool=[](const Mat& x) {
        Mat out;
        boxFilter(x,out,-1,Size(29,29));
        return out;
    };
    const Mat a=band(y,2.5,10.),b=band(registered,2.5,10.);
    Mat gain;
    sqrt((pool(a.mul(a))+9.)/(pool(b.mul(b))+9.),gain);
    gain=smooth(cv::max(.52,cv::min(gain,1.32)),4.);
    const Mat body=smooth(y,7.)+gain.mul(registered-smooth(registered,7.));
    // Choose a sensor bandwidth in a bounded range. Preserve the donor
    // if already within the reference motion image's usable bandwidth.
    auto energy=[&](const Mat& v) {
        Scalar avg,sd;
        meanStdDev(band(v,.65,2.2)(region),avg,sd);
        return sd[0];
    };
    const double budget=std::clamp(1.18*energy(y),2.05,6.6);
    Mat best=body;
    for (double sigma : {.55,.85,1.20,1.55}) {
        if (energy(best)<=budget) break;
        Mat filtered=smooth(body,sigma);
        if (energy(filtered)<.94*budget) {
            const double t=std::clamp((energy(best)-budget)/std::max(1.e-6,energy(best)-energy(filtered)),0.,1.);
            best=(1.-t)*best+t*filtered;
            break;
        }
        best=filtered;
    }
    return {paint(toned),paint(body),paint(best)};
}

// Keep the expression branch's geometry under clipped lights and shadows.
// Restore only supported low frequency illumination and attenuated chroma.
Mat relightExpression(const Mat& raw,const Mat& image) {
    requireFace(raw);
    requireFace(image);
    const Mat src=cast(raw,CV_32F), gen=cast(image,CV_32F);
    const Mat y=luma(src), z=luma(gen);
    const Mat delta=clip(.42*smooth(y-z,9.),42.);
    const Mat chroma=smooth((src-color(y))-(gen-color(z)),4.);
    return cast(gen+color(delta)+clip(.38*chroma,24.),CV_8U);
}

bool assessStructure(const Mat& raw, SharpView& view) {
    requireFace(raw);
    requireFace(view.image);
    return assess(raw, view) && view.detail <= 7.5;
}

// Conditional detail transfer. Only trust fine structure from the
// generated face along edges supported by the second exposure.
Mat transferSupportedDetail(const Mat& target,const Mat& donor) {
    requireFace(target);
    requireFace(donor);
    Mat grid,weight;
    faceGrid(target.size(),grid,weight);
    const Mat y=luma(cast(target,CV_32F)),z=luma(cast(donor,CV_32F));
    const Mat flow=correspondence(y,z,grid);
    Mat aligned;
    remap(z,aligned,grid+smooth(flow,2.),noArray(),INTER_CUBIC,BORDER_REFLECT_101);
    Mat a=smooth(y,1.7)-smooth(y,5.5),b=smooth(aligned,1.7)-smooth(aligned,5.5);
    Mat u=smooth(a.mul(a),5.),v=smooth(b.mul(b),5.),c=smooth(a.mul(b),5.),den;
    cv::sqrt((u+2.).mul(v+2.),den);
    Mat gate=cv::min(1.,cv::max(0.,(c/den-.25)*1.75));
    Mat hi=(aligned-smooth(aligned,2.8)),base=(y-smooth(y,2.8));
    // Keep local detail when the draft has less structure, or when
    // a competing geometry would need to replace a real contour.
    Mat high=smooth(hi.mul(hi),5.),low=smooth(base.mul(base),5.);
    Mat mix=cv::min(.83,cv::max(0.,1.-.55*(low+1.)/(high+1.)));
    Mat delta=weight.mul(mix.mul(gate)).mul(hi-base);
    delta-=smooth(delta,4.);
    return cast(cast(target,CV_32F)+color(clip(delta,20.)),CV_8U);
}

cv::Mat edgePortrait(const Mat& raw, const Mat& shutter, const Mat& draft, bool conservative) {
    requireFace(raw);
    requireFace(shutter);
    requireFace(draft);
    Mat grid, weight;
    faceGrid(raw.size(), grid, weight);
    const Mat base = luma(cast(shutter, CV_32F));
    const Mat flow = correspondence(base, luma(cast(draft, CV_32F)), grid);
    Mat aligned;
    remap(draft, aligned, grid + .85*smooth(flow, 3.), noArray(), INTER_CUBIC, BORDER_REFLECT_101);
    const Pyramid a(luma(cast(raw, CV_32F))), b(base), c(luma(cast(aligned, CV_32F)));
    Mat delta = Mat::zeros(base.size(), CV_32F);
    constexpr double amount[]{.70, .54, .36, .18};
    for (size_t i = 0; i < b.bands.size(); ++i)
        scaleAdd(edgeEstimate(i, a, b, c), conservative ? amount[i] : 1., delta, delta);
    // Do not replace large-scale geometry, illumination or chroma.
    const Mat local = weight.mul(clip(delta - smooth(delta, 8.6), 27.));
    return cast(cast(shutter, CV_32F) + color(local), CV_8U);
}


cv::Mat fitPortrait(const cv::Mat& raw, const cv::Mat& draft, bool calibrated) {
    requireFace(raw);
    if (!calibrated)
        return project(raw,draft,nullptr);
    const auto levels = predictLevels(luma(cast(raw,CV_32F)));
    return project(raw,draft,&levels);
}

std::vector<SharpView> selectFitted(const cv::Mat& raw, const std::array<cv::Mat, 2>& pair) {
    requireFace(raw);
    std::vector<SharpView> views;
    for (int i = 0; i < 2; ++i) {
        requireFace(pair[i]);
        SharpView v{pair[i]};
        v.hypothesis = i;
        if (!assess(raw, v))
            continue;
        std::array<double, 4> scores{};
        if (views.empty() || (changedRegions(views.front().image, v.image, scores) &&
                              changedRegions(v.image, views.front().image, scores)))
            views.push_back(std::move(v));
    }
    return views;
}

bool inEdgeDomain(const Mat& raw) {
    requireFace(raw);
    const auto bgr = mean(raw(Rect(147, 192, 218, 212)));
    const double light = .114*bgr[0] + .587*bgr[1] + .299*bgr[2];
    // Observed mean luma extrema over the 70 calibration images. Allow
    // half the observed range on either side, but reject strong red casts.
    constexpr double low = 59.28435898, high = 104.88675690;
    constexpr double margin = .5*(high-low);
    return light >= low-margin && light <= high+margin && !(bgr[2]-bgr[1] > 26. && light < 110.);
}

// Shadow compression and a small change of face scale provide alternative
// conditioning signals. The original stays the only target for replay.
static bool shadowCast(const Mat& bgr) {
    const auto v = mean(bgr(Rect(147,192,218,212)));
    return v[2]-v[1] > 26. && .114*v[0]+.587*v[1]+.299*v[2] < 110.;
}

static Mat boxAverage(const Mat& p, int size) {
    Mat meanImage;
    blur(p, meanImage, Size(size,size));
    return meanImage;
}

static Mat expose(const Mat& raw, const Mat& anchor, bool alternate) {
    const Rect roi(147,192,218,212);
    Mat x = cast(raw, CV_32F), y = luma(x), value;
    if (shadowCast(x)) {
        Mat red;
        extractChannel(x, red, 2);
        Mat light = smooth(.8*red+.2*y, 1.25);
        if (alternate) {
            cv::sqrt(cv::min(1.,light/176.), value);
            value = 64.+120.*value;
        } else {
            cv::log(1.+light/7., value);
            value = 25.+(186./std::log1p(190./7.))*value;
        }
    } else {
        Mat light = .28*y+.72*luma(cast(anchor,CV_32F));
        const double lo = percentile(light(roi),.05), hi = percentile(light(roi),.95);
        value = 134.+std::clamp(100./std::max(1.,hi-lo),.78,2.65)*(light-.5*(lo+hi));
    }
    Mat v = value+clip(.46*(135.-boxAverage(value,59)),29.);
    v += clip(.36*band(v,1.,5.),18.);
    return cast(color(v)+clip(.30*(x-color(y)),11.),CV_8U);
}

struct LightResult {
    SharpView view;
    double quality, weakest;
};

static bool matchLight(const Mat& raw, const Mat& draft, LightResult& result) {
    Mat grid, weight;
    faceGrid(raw.size(), grid, weight, true);
    Mat base = cast(raw,CV_32F), y = luma(base);
    Mat source = cast(draft,CV_32F), moved;
    const Rect roi(145,190,223,213);
    Mat flow = boxAverage(correspondence(y,luma(source),grid),23);
    remap(source,moved,grid+.66*flow,noArray(),INTER_CUBIC,BORDER_REFLECT_101);
    if (shadowCast(raw))
        base = .085*base+.915*color(133.+.72*(y-mean(y(roi))[0]));
    const Mat z = luma(base), t = luma(moved);
    const double gain = std::clamp(deviation(z(roi))/std::max(1.,deviation(t(roi))),.48,1.14);
    Mat detail = moved-boxAverage(moved,61);
    Mat canvas = base + color(weight).mul(gain*detail+boxAverage(base,61)-base);
    Mat light = luma(canvas), fine = light-smooth(light,1.55);
    Mat residual = std::clamp(2.8/(deviation(fine(roi))+.01)-1.,0.,.8)*fine;
    Mat correction = smooth(z-light,2.3);
    for (double factor : {0.,.34,.57,.73,.86,.96,1.07}) {
        // Only adjust smooth luminance. Stop at the first sufficient fit.
        auto& v = result.view;
        v.image = cast(canvas+color(weight.mul(residual+factor*correction)),CV_8U);
        if (assess(raw,v,false,&result.weakest)) {
            result.quality = v.replay+v.support+.15*std::log1p(std::min(5.,v.detail))-.075*factor;
            return true;
        }
    }
    return false;
}

std::vector<SharpView> lightCandidates(const Mat& raw, const std::vector<Mat>& drafts) {
    requireFace(raw);
    if (drafts.empty() || drafts.size()>3)
        throw std::invalid_argument("Expected one to three lighting drafts.");
    std::vector<LightResult> ranked;
    for (size_t i=0; i<drafts.size(); ++i) {
        requireFace(drafts[i]);
        LightResult candidate{};
        candidate.view.hypothesis = static_cast<int>(i);
        if (matchLight(raw,drafts[i],candidate))
            ranked.push_back(std::move(candidate));
    }
    if (ranked.empty())
        return {};
    std::stable_sort(ranked.begin(),ranked.end(),[](const LightResult& a, const LightResult& b) {
        return a.quality > b.quality;
    });
    // A strong overall replay can mask an unsupported eyelid or mouth.
    // Keep the best view even when only a weaker pair is mutually distinct.
    std::vector<SharpView> chosen{ranked.front().view};
    for (size_t i=1; i<ranked.size(); ++i) {
        if (std::min(ranked.front().weakest,ranked[i].weakest)>=.90 &&
            differentShutterViews(chosen.front().image,ranked[i].view.image)) {
            chosen.push_back(ranked[i].view);
            break;
        }
    }
    return chosen;
}

// Keep the source photograph fixed. Vary only the lighting assumption fed to
// the face generator. The reflected-light alternative is not a glasses detector.
namespace {
const Rect toneRegion(143, 185, 227, 215);

float easing(double v) {
    v = std::clamp(v, 0., 1.);
    return static_cast<float>(v * v * (3. - 2. * v));
}

bool tinted(const Mat& bgr) {
    const auto m = mean(bgr(toneRegion));
    return m[2] - m[1] > 26. && m[0]*.114 + m[1]*.587 + m[2]*.299 < 110.;
}

Mat logCondition(const Mat& raw) {
    Mat pixels = cast(raw, CV_32F), y = luma(pixels), value;
    cv::log(y + 11., value);
    value -= .56 * smooth(value, 25.);
    Mat tint = pixels - color(y);
    if (tinted(raw)) {
        Mat planes[3];
        split(tint, planes);
        Mat chroma = planes[2] - .48 * planes[0];
        const double a = percentile(chroma(toneRegion), .10), b = percentile(chroma(toneRegion), .90);
        value += (.18 / std::max(b - a, 15.)) * (chroma - (a+b)*.5);
    }
    const double lo = percentile(value(toneRegion), .03), hi = percentile(value(toneRegion), .97);
    Mat guide = (value - (lo+hi)*.5) * (116. / std::max(hi-lo, 1.e-4)) + 140.;
    guide += clip(.54 * band(guide, 1.2, 6.), 17.);
    return cast(color(guide) + clip(.28 * tint, 13.), CV_8U);
}

Mat diffuseCondition(const Mat& raw) {
    const Mat y = luma(cast(raw, CV_32F));
    Mat base = smooth(y, 3.), local = smooth(y, 14.), broad = smooth(base, 25.);
    if (tinted(raw)) {
        // Retain more of the eye shape where the red channel is dominant.
        Mat small, median;
        resize(base, small, {128,128}, 0, 0, INTER_AREA);
        medianBlur(cast(small, CV_8U), median, 11);
        resize(cast(median, CV_32F), broad, base.size(), 0, 0, INTER_CUBIC);
    }
    const bool dark = tinted(raw);
    // In this hypothesis bright eye-band boundaries may be specular. Suppress
    // them in the guide but retain negative contrast at the aligned eye sites.
    for (int j = 0; j < base.rows; ++j) {
        auto* row = base.ptr<float>(j);
        const float bandWeight = easing((j-163.)/45.) * easing((310.-j)/35.);
        if (bandWeight == 0.f) continue;
        for (int i = 0; i < base.cols; ++i) {
            const float w = bandWeight * easing((200. - std::abs(i-256.))/50.);
            if (dark) {
                const float median = broad.at<float>(j,i);
                const float delta = row[i] - median;
                row[i] -= w * (delta < 0.f ? .43f : .85f) * delta;
                continue;
            }
            const auto eye = [&](int center) {
                const double x = (i-center)/40., v = (j-238.)/21.;
                return std::exp(-x*x-v*v);
            };
            const float dip = std::min(0.f, row[i] - local.at<float>(j,i));
            const double estimate = broad.at<float>(j,i) + 1.65*(eye(190)+eye(322))*dip;
            row[i] += w * static_cast<float>(estimate-row[i]);
        }
    }
    const double lo = percentile(base(toneRegion), .05), hi = percentile(base(toneRegion), .95);
    Mat guide = 148. + (base - .5*(lo+hi)) * (91. / std::max(hi-lo, 10.));
    guide += .33 * (142. - smooth(guide, 33.));
    return cast(color(guide), CV_8U);
}

Mat litProjection(const Mat& raw, const Mat& draft) {
    Mat pixels = cast(raw, CV_32F), y = luma(pixels), chroma = pixels - color(y);
    if (tinted(raw)) {
        const double a = percentile(y(toneRegion), .04), b = percentile(y(toneRegion), .96);
        y = 74. + (y - a) * std::min(1., 116. / std::max(1., b-a));
        y -= .58 * cv::max(y - 197., 0.);
        chroma *= .33;
    } else if (mean(y(toneRegion))[0] > 145.) {
        y -= 24.;
        chroma *= .73;
    }
    const Mat z = luma(cast(draft, CV_32F));
    auto amplitude = [](const Mat& channel) -> Mat {
        Mat t = band(channel, 3., 14.), v;
        cv::sqrt(boxAverage(t.mul(t), 45) + .65, v);
        return v + 2.;
    };
    Mat gain;
    cv::sqrt(cv::max(.23, cv::min(1.65, amplitude(y) / amplitude(z))), gain);
    const Mat a = smooth(y, 12.), b = smooth(z, 12.);
    const Mat delta = gain.mul(z - b) - (y - a);
    const Mat shade = .33 * clip(b - a, 35.);
    for (int j = 0; j < y.rows; ++j) {
        auto* row = y.ptr<float>(j);
        for (int i = 0; i < y.cols; ++i) {
            const double radius = std::hypot((j-305.)/126., (i-256.)/149.);
            const float w = easing((1.31-radius)/.38) * easing((j-188.)/41.);
            row[i] += std::clamp(w * delta.at<float>(j,i), -72.f, 72.f) + w * shade.at<float>(j,i);
        }
    }
    return cast(chroma + color(y), CV_8U);
}
}

std::vector<SharpView> selectReflectance(const cv::Mat& raw, const std::array<cv::Mat, 2>& drafts) {
    requireFace(raw);
    std::vector<SharpView> result;
    for (size_t i = 0; i < drafts.size(); ++i) {
        requireFace(drafts[i]);
        SharpView v{litProjection(raw, drafts[i])};
        v.hypothesis = 61 + static_cast<int>(i);
        if (!assessStructure(raw, v)) continue;
        if (!result.empty() && !differentShutterViews(result.front().image, v.image)) continue;
        result.push_back(std::move(v));
    }
    return result;
}

namespace {
// The band used for motion estimation suppresses colour and broad shadows.
// Bound the warp so it cannot replace the movement between exposure states.
Mat registeredDetail(const Mat& target, const Mat& render) {
    auto signal = [](const Mat& y) {
        const Mat b = band(y,1.6,8.);
        Mat energy;
        cv::sqrt(boxAverage(b.mul(b),25)+1.,energy);
        return cast(122.+38.*b/energy,CV_8U);
    };
    Mat flow;
    calcOpticalFlowFarneback(signal(target),signal(render),flow,.5,4,39,4,7,1.4,0);
    flow = smooth(flow,7.);
    for (int j=0; j<flow.rows; ++j) {
        auto* row = flow.ptr<Vec2f>(j);
        for (int i=0; i<flow.cols; ++i) {
            const auto step = row[i];
            const float factor = std::min(1.f,10.f/(std::sqrt(step.dot(step))+.01f));
            row[i] = Vec2f(float(i),float(j)) + factor*step;
        }
    }
    Mat aligned;
    remap(render,aligned,flow,noArray(),INTER_CUBIC,BORDER_REFLECT_101);
    return aligned;
}

Mat patchStrength(const Mat& field) {
    Mat s;
    cv::sqrt(boxAverage(field.mul(field),29)+.25,s);
    return s;
}

std::array<Mat,2> transferredDetail(const Mat& frame, const Mat& render) {
    const Mat source = cast(frame,CV_32F);
    const Mat x = luma(source), z = registeredDetail(x,luma(cast(render,CV_32F)));
    const Mat a = band(x,1.65,6.), b = band(z,1.65,6.);
    const Mat agreement = boxAverage(a.mul(b),29)/patchStrength(a).mul(patchStrength(b));
    const Mat weight = .20+.66*cv::min(1.,cv::max(0.,agreement));
    auto derivatives = [](const Mat& y) {
        const Mat p = smooth(y,1.2);
        std::array<Mat,2> gradient;
        Sobel(p,gradient[0],-1,1,0,3,.125);
        Sobel(p,gradient[1],-1,0,1,3,.125);
        return gradient;
    };
    auto u = derivatives(x), v = derivatives(z);
    auto dot = [](const auto& first, const auto& second) -> Mat {
        return first[0].mul(second[0])+first[1].mul(second[1]);
    };
    Mat norm;
    cv::sqrt(dot(u,u).mul(dot(v,v))+.4,norm);
    const Mat sameDirection = smooth(cv::min(1.,cv::max(.05,.55+.65*dot(u,v)/norm)),1.5);
    const Mat primary = x-smooth(x,4.2), guide = z-smooth(z,4.2);
    const Mat gain = cv::min(1.1,cv::max(.46,1.42*patchStrength(primary)/patchStrength(guide)));
    Mat delta = weight.mul(sameDirection).mul(gain.mul(guide)-primary)+.19*clip(primary,12.);
    delta -= smooth(delta,3.8);
    // The second proposal gives eye detail a larger budget while preserving
    // the lower frequencies of every feature, including the mouth.
    const Mat fine = delta-smooth(delta,2.35);
    const Mat scale = patchStrength(band(x,.65,2.2));
    const Mat change = patchStrength(band(fine,.65,2.2));
    Mat mask(x.size(),CV_32F), eyes(x.size(),CV_32F);
    for (int j=0; j<x.rows; ++j) {
        auto* faceRow = mask.ptr<float>(j);
        auto* eyeRow = eyes.ptr<float>(j);
        for (int i=0; i<x.cols; ++i) {
            const double radius = std::hypot((j-305.)/126.,(i-256.)/149.);
            faceRow[i] = easing((1.31-radius)/.38)*easing((j-188.)/41.);
            const double dx = (std::abs(i-256.)-64.)/39., dy = (j-240.)/27.;
            eyeRow[i] = static_cast<float>(std::exp(-.5*(dx*dx+dy*dy)));
        }
    }
    const Mat allowance = cv::min(3.,cv::max(.65,1.1*scale));
    const Mat limit = cv::min(1.,allowance.mul(.22+.45*eyes)/change);
    const Mat local = mask.mul(.24+.75*eyes).mul(limit);
    return {cast(source+color(mask.mul(clip(delta,24.))),CV_8U),
            cast(source+color(local.mul(clip(fine,21.))),CV_8U)};
}

const SharpView& closestRender(const Mat& frame, size_t index, const std::vector<SharpView>& renders) {
    for (const auto& v : renders)
        if (v.hypothesis == 91+int(index)) return v;
    if (renders.size()==1) return renders.front();
    const SharpView* closest = &renders.front();
    double best = -2.;
    for (const auto& v : renders) {
        auto copy = v;
        assess(frame,copy,true);
        if (copy.replay > best) {
            best = copy.replay;
            closest = &v;
        }
    }
    return *closest;
}

bool separate(const std::vector<SharpView>& selected, const Mat& image) {
    return std::all_of(selected.begin(),selected.end(),[&](const SharpView& a) {
        return differentShutterViews(a.image,image);
    });
}
} // namespace

std::vector<SharpView> combineTrajectory(const Mat& raw, const std::vector<Mat>& states,
                                         const std::vector<SharpView>& renders) {
    requireFace(raw);
    if (states.empty() || states.size()>4 || renders.size()>4)
        throw std::invalid_argument("Invalid number of motion states or renders.");
    for (const auto& frame : states) requireFace(frame);
    for (const auto& v : renders) requireFace(v.image);
    std::array<std::vector<SharpView>,2> families;
    const bool lighting = tinted(raw) || mean(luma(cast(raw,CV_32F))(toneRegion))[0] > 145.;
    if (!renders.empty() && !lighting) {
        for (size_t i=0; i<states.size(); ++i) {
            const auto& guide = closestRender(states[i],i,renders);
            const auto images = transferredDetail(states[i],guide.image);
            for (size_t k=0; k<images.size(); ++k) {
                if (!separate(families[k],images[k])) continue;
                SharpView proposal{images[k]};
                proposal.hypothesis = (k==0 ? 101 : 111)+int(i);
                families[k].push_back(proposal);
            }
        }
    }
    std::vector<SharpView> output;
    auto include = [&](const std::vector<SharpView>& group) {
        for (auto v : group) {
            if (output.size()==4) break;
            if (assessStructure(raw,v) && v.detail>=1.60 && separate(output,v.image))
                output.push_back(v);
        }
    };
    include(families[0]);
    include(renders);
    include(families[1]);
    return output;
}

// Retain each hypothesis's spatial conditioning, but regularize coarse style
// and colour across observations of the same face during one exposure.
std::vector<SharpView> SharpGenerator::trajectory(const Mat& raw, ov::InferRequest& motion, bool combine) {
    requireFace(raw);
    const auto changes = inferChanges(raw, motion);
    const auto motionStates = exposureStates(raw, changes, componentTrack(raw, motion));
    auto states = motionStates;
    const bool lighting = states.size() < 2 || tinted(raw) ||
                          mean(luma(cast(raw, CV_32F))(toneRegion))[0] > 145.;
    if (lighting) states = {raw, raw};
    std::vector<Features> features;
    Mat common = Mat::zeros(16, 512, CV_32F);
    for (size_t i = 0; i < states.size(); ++i) {
        const Mat guide = lighting && i ? diffuseCondition(raw) : logCondition(states[i]);
        features.push_back(encode(guide));
        common += Mat(16, 512, CV_32F, features.back()[0].data<float>());
    }
    common /= double(features.size());
    std::vector<Mat> drafts;
    for (auto& f : features) {
        Mat style(16, 512, CV_32F, f[0].data<float>());
        // Keep the intermediate styles more independent for expression.
        for (int j = 0; j < style.rows; ++j) {
            const double share = j < 4 ? .72 : (j < 10 ? .22 : .86);
            Mat row = style.row(j);
            addWeighted(row, 1.-share, common.row(j), share, 0., row);
        }
        drafts.push_back(decode(f));
    }
    auto renders = finishTrajectory(raw, states, drafts);
    if (combine) return combineTrajectory(raw, motionStates, renders);
    return renders;
}

// Estimate a guide in the aligned face grid. Let the other eye
// contribute local contrast only where one side has lost information.
// This is a proposal for the generator, never the final reconstruction.
Mat reflectionGuide(const Mat& raw) {
    requireFace(raw);
    const Mat pixels = cast(raw, CV_32F);
    const Mat y = luma(pixels);
    const bool dark = tinted(raw);
    Mat source = y;
    if (dark) {
        Mat bgr[3];
        split(pixels, bgr);
        source = .75*bgr[2] + .25*y;
    }
    Mat m = smooth(source, 2.2);
    const Mat low = smooth(m, 19.);
    const Mat contrast = m - low;
    Mat other;
    flip(contrast, other, 1);
    Mat energy;
    cv::sqrt(boxAverage(contrast.mul(contrast), 31) + 4., energy);
    const Mat mask = cv::min(1., cv::max(0., ((dark ? -1. : 1.) * contrast - 6.) / energy));
    const Mat damage = smooth(mask, 6.);
    Mat opposite;
    flip(damage, opposite, 1);
    Mat fixed = m.clone();
    for (int j = 171; j < 304; ++j) {
        const double vertical = easing((j-171.)/40.) * easing((304.-j)/40.);
        for (int i = 95; i < 417; ++i) {
            const double x = std::abs(i-255.5);
            const double zone = vertical * easing((x-12.)/30.) * easing((160.-x)/50.);
            const double target = damage.at<float>(j,i), peer = opposite.at<float>(j,i);
            const double weight = zone * easing((target-.08)/.36) * easing((target-peer)/.22);
            const double observed = contrast.at<float>(j,i), reflected = other.at<float>(j,i);
            // Soften the corrupted side; an asymmetric pose should not be
            // forced to have two identical eyes.
            fixed.at<float>(j,i) += float(weight * (.55*reflected - .88*observed));
        }
    }
    const double a = percentile(fixed(toneRegion), .05), b = percentile(fixed(toneRegion), .95);
    // A nearly flat background must not amplify residual glare back to white.
    Mat guide = 148. + (fixed - .5*(a+b)) * (94. / std::max(b-a, 72.));
    guide += .42*(146. - smooth(guide, 27.));
    return cast(color(guide), CV_8U);
}

// A pair can differ in fine texture while preserving exactly the same
// expression. Check displaced whole features, independently of fine strokes.
bool differentFaceShape(const Mat& first, const Mat& second) {
    requireFace(first);
    requireFace(second);
    auto contours = [](const Mat& p) {
        return band(luma(cast(p, CV_32F)), 2.4, 10.);
    };
    const Mat a = contours(first), b = contours(second);
    auto distinctRegion = [](const Mat& src, const Mat& dst, Rect r) {
        Scalar meanValue, sd;
        meanStdDev(src(r), meanValue, sd);
        if (sd[0] < 1.) return false;
        Mat scores;
        matchTemplate(dst(r + Size(30,30) - Point(15,15)), src(r), scores, TM_CCOEFF_NORMED);
        double peak;
        minMaxLoc(scores, nullptr, &peak);
        return peak <= .92;
    };
    int count = 0;
    for (Rect area : {Rect(139,209,108,62), Rect(265,209,108,62), Rect(208,271,96,76), Rect(174,337,164,67)})
        if (distinctRegion(a,b,area) && distinctRegion(b,a,area)) ++count;
    return count >= 2;
}

std::vector<SharpView> SharpGenerator::reflectedPhases(const Mat& raw, const Mat& first, const Mat& last) {
    requireFace(raw);
    const std::vector<Mat> states{first, last};
    std::vector<Mat> drafts;
    for (const Mat& state : states) {
        Mat guide = reflectionGuide(state);
        Mat flipped, draft;
        flip(guide, flipped, 1);
        flip(decode(encode(flipped)), draft, 1);
        drafts.push_back(draft);
    }
    auto candidates = finishTrajectory(raw, states, drafts);
    if (candidates.size() == 2 && !differentFaceShape(candidates[0].image, candidates[1].image)) {
        if (candidates[1].replay > candidates[0].replay)
            std::swap(candidates[0], candidates[1]);
        candidates.resize(1);
    }
    return candidates;
}

// A reflection can stay fixed across the exposure. Cross each estimated
// position with both illumination guides before testing or deduplicating.
std::vector<SharpView> SharpGenerator::phaseLighting(const Mat& raw, const Mat& first, const Mat& last) {
    requireFace(raw);
    requireFace(first);
    requireFace(last);
    std::vector<Mat> drafts;
    const std::vector<Mat> states{first, last, first, last};
    for (size_t i = 0; i < states.size(); ++i) {
        const Mat guide = i < 2 ? logCondition(states[i]) : diffuseCondition(states[i]);
        drafts.push_back(decode(encode(guide)));
    }
    return finishTrajectory(raw, states, drafts);
}

std::vector<SharpView> finishTrajectory(const Mat& raw, const std::vector<Mat>& states,
                                        const std::vector<Mat>& drafts) {
    requireFace(raw);
    if (states.size() != drafts.size() || states.size() < 2 || states.size() > 4)
        throw std::invalid_argument("Expected two to four matching exposure states and drafts.");
    for (const auto& p : states) requireFace(p);
    for (const auto& p : drafts) requireFace(p);
    Mat grid, mask;
    faceGrid(raw.size(), grid, mask);
    std::vector<Mat> flow;
    Mat bias = Mat::zeros(raw.size(), CV_32FC2);
    for (size_t i = 0; i < drafts.size(); ++i) {
        const Mat target = luma(cast(states[i], CV_32F));
        const Mat guess = luma(cast(drafts[i], CV_32F));
        flow.push_back(smooth(correspondence(target, guess, grid), 4.));
        bias += flow.back();
    }
    // Correct a common, slowly varying registration error while keeping
    // the residual motion of individual eyelids and lips separate.
    bias = smooth(bias, 11.) / double(states.size());
    std::vector<Mat> proposals;
    std::vector<SharpView> output;
    for (size_t i = 0; i < drafts.size(); ++i) {
        Mat aligned;
        remap(drafts[i], aligned, grid + .68*flow[i] + .22*bias,
              noArray(), INTER_CUBIC, BORDER_REFLECT_101);
        const Mat proposal = litProjection(states[i], aligned);
        proposals.push_back(proposal);
        const Mat target = luma(cast(states[i], CV_32F));
        const Mat shaped = luma(cast(proposal, CV_32F));
        // Back off unsupported coarse features before sacrificing fine edges.
        for (double radius : {10., 6., 3.6}) {
            SharpView candidate;
            Mat low = smooth(target - shaped, radius);
            Mat correction = mask.mul(clip(low, 38.));
            candidate.image = cast(cast(proposal, CV_32F) + color(correction), CV_8U);
            candidate.hypothesis = 91 + static_cast<int>(i);
            if (!assessStructure(raw, candidate) || candidate.detail < 1.6) continue;
            if (std::all_of(output.begin(), output.end(), [&](const SharpView& other) {
                    return differentShutterViews(other.image, candidate.image);
                })) output.push_back(candidate);
            break;
        }
    }
    // A valid short exposure can drift too far to pass the single-frame
    // replay test. Re-estimate its low frequencies from the observation.
    // Keep the already accepted images intact, including their ordering.
    const Mat scene = cast(raw, CV_32F);
    const Mat observed = luma(scene);
    for (size_t i = 0; i < proposals.size(); ++i) {
        const int id = 91 + static_cast<int>(i);
        if (std::any_of(output.begin(), output.end(), [&](const SharpView& v) {
                return v.hypothesis == id;
            })) continue;
        const Mat z = luma(cast(proposals[i], CV_32F));
        const Mat time = luma(cast(states[i], CV_32F));
        for (double width : {6., 3.5, 2.3}) {
            const Mat low = smooth(observed, width);
            const Mat drift = smooth(time, width) - low;
            const Mat detail = z - smooth(z, width);
            const Mat delta = clip(detail + (.07*width)*drift + low - observed, 70.);
            SharpView view;
            view.hypothesis = id;
            view.image = cast(scene + color(mask.mul(delta)), CV_8U);
            if (!assessStructure(raw, view) || view.detail < 1.6) continue;
            if (std::all_of(output.begin(), output.end(), [&](const SharpView& other) {
                    return differentShutterViews(other.image, view.image);
                })) output.push_back(view);
            break;
        }
    }
    return output;
}

// A face detector cannot fix the exact crop of a blurred face. Sample a
// small set of distinct alignments, then undo each transform before grading.
// Reflections are used only as generator input, never as extra observations.
std::vector<SharpView> SharpGenerator::reframed(const Mat& raw, ov::InferRequest& motion) {
    auto result = profileViews(raw, trajectory(raw, motion, true));
    struct Alignment { double sx, sy, x, y; };
    static constexpr Alignment trials[] = {
        {-.89, .95, 6., -8.}, {1.09, 1.12, -6., 9.}, {-1.04, .91, -4., 6.}
    };
    int id = 130;
    for (const auto& t : trials) {
        if (result.size() == 4) break;
        ++id;
        const Matx23d warp(t.sx, 0., 255.5*(1.-t.sx)+t.x, 0., t.sy, 280.*(1.-t.sy)+t.y);
        Mat guide, draft;
        warpAffine(id == 133 ? diffuseCondition(raw) : logCondition(raw), guide,
                   warp, raw.size(), INTER_CUBIC, BORDER_REFLECT_101);
        warpAffine(decode(encode(guide)), draft, warp, raw.size(),
                   INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REFLECT_101);
        appendAlignedView(raw, draft, id, result);
    }
    return result;
}

void appendAlignedView(const Mat& raw, const Mat& draft, int id, std::vector<SharpView>& result) {
    requireFace(raw);
    requireFace(draft);
    if (result.size() > 4) throw std::invalid_argument("Too many portrait candidates.");
    for (const auto& v : result) requireFace(v.image);
    if (result.size() == 4) return;
    const Mat scene = cast(raw, CV_32F), y = luma(scene);
    Mat grid, mask, aligned;
    faceGrid(raw.size(), grid, mask);
    const Mat flow = correspondence(y, luma(cast(draft, CV_32F)), grid);
    remap(draft, aligned, grid + .65*smooth(flow, 6.), noArray(), INTER_CUBIC, BORDER_REFLECT_101);
    const Mat z = luma(cast(aligned, CV_32F));
    // Anchor shades and colour in the input. Transfer a progressively narrower
    // band of the proposed face if coarse shapes disagree with the exposure.
    const Mat local = band(z, 1., 5.);
    Mat contrast;
    cv::sqrt(boxAverage(local.mul(local), 31) + 1., contrast);
    const Mat gain = cv::min(1.42, cv::max(.72, 8. / (contrast + 3.)));
    for (double width : {13., 8., 5., 3.}) {
        Mat delta = gain.mul(z - smooth(z, width)) - (y - smooth(y, width));
        SharpView candidate;
        candidate.hypothesis = id;
        candidate.image = cast(scene + color(mask.mul(clip(delta, 68.))), CV_8U);
        if (!assessStructure(raw, candidate) || candidate.detail < 1.6) continue;
        for (const auto& v : result)
            if (!differentShutterViews(v.image, candidate.image)) return;
        result.push_back(candidate);
        return;
    }
}

namespace {
// Estimate a narrow-lid interpretation using dark arcs in the observation.
// Search includes both slopes so a tilted face does not get horizontal lids.
Mat narrowGuide(const Mat& raw, const Mat& estimate) {
    Mat guide = cast(logCondition(raw),CV_32F);
    const Mat y = luma(cast(estimate,CV_32F));
    const Mat trace = smooth(y,2.1)-smooth(y,8.);
    const Mat base = smooth(guide,7.);
    for (int eye : {190,322}) {
        double best = -1.e30;
        int cx=eye, cy=240, tilt=0;
        for (int x=eye-16;x<=eye+16;x+=4)
            for (int j=221;j<=257;j+=2)
                for (int t=-9;t<=9;t+=3) {
                    double score = 0.;
                    for (int dx=-24;dx<=24;dx+=2) {
                        double z=dx/26.;
                        int pos=j+cvRound(t*z-4*z*z);
                        score-=std::clamp(trace.at<float>(pos,x+dx),-14.f,14.f);
                    }
                    score=score/25.-.004*((x-eye)*(x-eye)+(j-239)*(j-239))-.008*t*t;
                    if (score>best) { best=score; cx=x; cy=j; tilt=t; }
                }
        if (best<.35) continue;
        for (int j=cy-35;j<=cy+35;++j)
            for (int x=cx-44;x<=cx+44;++x) {
                const double z=(x-cx)/29., distance=j-cy-tilt*z+4*z*z;
                const float alpha=easing((1.4-std::abs(z))/.72)*easing((25.-std::abs(distance))/14.);
                const float depth=static_cast<float>(std::min(74.,39.+3.*best)*std::exp(-distance*distance/10.));
                auto& pixel = guide.at<Vec3f>(j,x);
                pixel += alpha*(.80f*(base.at<Vec3f>(j,x)-pixel)-Vec3f::all(depth));
            }
    }
    return cast(guide,CV_8U);
}
} // namespace

namespace {
// Colour differences relative to the middle of the same face can reveal
// that a predicted eye site lies on the background in a profile view.
Mat chromaSupport(const Mat& raw) {
    const Mat image = smooth(cast(raw,CV_32F),5.);
    const Scalar centre = mean(image(Rect(234,265,44,48)));
    Mat mask(raw.size(),CV_32F);
    for (int j=0;j<raw.rows;++j) {
        const auto* p = image.ptr<Vec3f>(j);
        auto* weight = mask.ptr<float>(j);
        for (int x=0;x<raw.cols;++x) {
            const double u = p[x][2]-p[x][1]-(centre[2]-centre[1]);
            const double v = p[x][0]-p[x][1]-(centre[0]-centre[1]);
            weight[x] = easing((38.-std::hypot(u,v))/20.);
        }
    }
    return mask;
}

} // namespace

std::vector<SharpView> SharpGenerator::visibleLid(const Mat& raw) {
    requireFace(raw);
    Mat support=chromaSupport(raw);
    Mat guide=narrowGuide(raw,lineEstimate(raw));
    Mat source=logCondition(raw);
    // Do not impose a lid on top of an occluder. A chroma match is
    // insufficient proof of visibility, so still require the replay gate.
    Mat blend=cast(guide,CV_32F)-cast(source,CV_32F);
    Mat condition=cast(cast(source,CV_32F)+blend.mul(color(support)),CV_8U);
    Mat draft=decode(encode(condition));
    std::vector<SharpView> views;
    appendAlignedView(raw,draft,143,views);
    if (views.empty()) return {};
    auto& v=views.front();
    Mat base=cast(raw,CV_32F);
    Mat residual=cast(v.image,CV_32F)-base;
    v.image=cast(base+residual.mul(color(support)),CV_8U);
    if (!assessStructure(raw,v) || v.detail<1.6) return {};
    return views;
}

// Replace only one appearance. Multiple collisions could merge two distinct
// interpretations. Keep the established local regression for its own mode.
void retainLine(std::vector<SharpView>& views, const SharpView& line) {
    if (views.size()>4) throw std::invalid_argument("Too many portrait candidates.");
    if (line.image.empty()) return;
    requireFace(line.image);
    SharpView* overlap=nullptr;
    for (auto& v:views) {
        requireFace(v.image);
        if (differentShutterViews(v.image,line.image)) continue;
        if (overlap) return;
        overlap=&v;
    }
    if (!overlap) {
        if (views.size()<4) views.push_back(line);
    } else if (overlap->hypothesis!=121 && line.detail>overlap->detail &&
               line.replay>=overlap->replay-.02 && line.support>=overlap->support-.02) {
        *overlap=line;
    }
}

std::vector<SharpView> SharpGenerator::lids(const Mat& raw, ov::InferRequest& motion) {
    auto views = reframed(raw,motion);
    if (views.size()==4) return views;
    const Mat estimate = lineEstimate(raw);
    const auto tone=mean(raw(toneRegion));
    // Direct contrast transfer can amplify screen patterns and clipping.
    if (!tinted(raw) && tone[0]*.114+tone[1]*.587+tone[2]*.299<=145.) {
        retainLine(views,lineView(raw,estimate));
    }
    if (views.size()<4)
        appendAlignedView(raw,decode(encode(narrowGuide(raw,estimate))),142,views);
    return views;
}

std::vector<SharpView> SharpGenerator::reflectance(const Mat& raw) {
    requireFace(raw);
    return selectReflectance(raw, {decode(encode(logCondition(raw))), decode(encode(diffuseCondition(raw)))});
}

namespace {
Mat lineSpread(int angle, int length) {
    const double rad = angle * CV_PI / 180.;
    const int r = (length + 1) / 2 + 1;
    Mat kernel = Mat::zeros(2*r+1, 2*r+1, CV_32F);
    for (int i = 0; i <= length*5; ++i) {
        const double t = .2*i - .5*length;
        const double x = r+t*std::cos(rad), y = r+t*std::sin(rad);
        const int u = static_cast<int>(x), v = static_cast<int>(y);
        for (int a : {0,1})
            for (int b : {0,1})
                kernel.at<float>(v+b,u+a) += static_cast<float>((1.-std::abs(x-u-a))*(1.-std::abs(y-v-b)));
    }
    return kernel / sum(kernel)[0];
}

Mat sweep(const Mat& signal, const Mat& kernel) {
    Mat out;
    filter2D(signal, out, -1, kernel);
    return out;
}

struct Trajectory {
    int angle = 0, length = 0;
    Point offset;
};

Trajectory estimateLine(const Mat& input, const Mat& proposal) {
    auto shrink = [](const Mat& y) {
        Mat small;
        resize(y, small, {128,128}, 0., 0., INTER_AREA);
        return band(small, .6, 3.);
    };
    const Mat goal = shrink(input)(Rect(35,49,58,55)), source = shrink(proposal);
    Trajectory best;
    double peak = -2.;
    auto attempt = [&](int angle, int length) {
        Mat scores;
        matchTemplate(sweep(source, lineSpread(angle,length))(Rect(19,33,90,87)), goal,
                      scores, TM_CCOEFF_NORMED);
        Point shift;
        double score;
        minMaxLoc(scores, nullptr, &score, nullptr, &shift);
        if (score > peak) {
            peak = score;
            best = {angle, length, (shift-Point(16,16))*4};
        }
    };
    for (int a = 0; a < 180; a += 12)
        for (int l = 5; l <= 21; l += 4) attempt(a,l);
    const auto coarse = best;
    for (int a = coarse.angle-8; a <= coarse.angle+8; a += 4)
        for (int l = coarse.length-2; l <= coarse.length+2; l += 2) attempt(a,l);
    best.length *= 4;
    return best;
}

// Correct only the residual visible through the estimated exposure. The
// centered symmetric PSF is its own transpose away from the image border.
Mat backProject(const Mat& raw, const Mat& draft) {
    const Mat y = luma(cast(raw,CV_32F)), z = luma(cast(draft,CV_32F));
    const auto motion = estimateLine(y,z);
    const Mat kernel = lineSpread(motion.angle,motion.length);
    const Mat base = smooth(y, 32.);
    Mat detail = z - smooth(z,32.);
    const Mat goal = y - sweep(base,kernel);
    for (int step = 0; step < 4; ++step) {
        const Mat error = goal - sweep(detail,kernel);
        detail += .82*clip(sweep(error,kernel), 28.);
    }
    Mat delta = clip(base + detail - y, 92.);
    for (int j = 0; j < y.rows; ++j) {
        float* row = delta.ptr<float>(j);
        for (int i = 0; i < y.cols; ++i)
            row[i] *= easing((1.35-std::hypot((j-300.)/128., (i-256.)/149.))/.36);
    }
    return cast(cast(raw,CV_32F) + color(delta),CV_8U);
}
}

bool assessDirectional(const Mat& raw, SharpView& view) {
    requireFace(raw);
    requireFace(view.image);
    const Mat y = luma(cast(raw,CV_32F)), z = luma(cast(view.image,CV_32F));
    const auto motion = estimateLine(y,z);
    const Mat observed = sweep(z,lineSpread(motion.angle,motion.length));
    const Mat target = band(y,2.,12.);
    const Rect face(136,196,240,210);
    const Point corner = motion.offset - Point(6,6);
    Mat scores;
    matchTemplate(band(observed,2.,12.)(Rect(face.tl()+corner,face.size()+Size(12,12))),
                  target(face), scores, TM_CCOEFF_NORMED);
    Point shift;
    minMaxLoc(scores,nullptr,nullptr,nullptr,&shift);
    shift += corner;
    Mat aligned;
    warpAffine(observed, aligned, Matx23d(1,0,-shift.x,0,1,-shift.y), y.size(),
               INTER_NEAREST, BORDER_REFLECT_101);
    view.replay = correlation(target,band(aligned,2.,12.),faceMask(y.size()));
    view.detail = deviation(band(cast(luma(view.image),CV_32F),.65,2.2)(Rect(134,180,242,219)));
    const Mat a = band(cast(luma(raw), CV_32F),4.,16.);
    const Mat b = band(cast(cast(aligned,CV_8U),CV_32F),4.,16.);
    return localSupport(a,b,view.support,true,nullptr) && view.replay >= .90 &&
           view.detail >= .85 && view.detail <= 7.5;
}

std::vector<SharpView> SharpGenerator::directional(const Mat& raw) {
    requireFace(raw);
    const std::array<Mat,2> drafts{decode(encode(logCondition(raw))), decode(encode(diffuseCondition(raw)))};
    auto result = selectReflectance(raw,drafts);
    for (int i = 0; i < 2; ++i) {
        // At most one image per decoded hypothesis, even if two fits pass.
        if (std::any_of(result.begin(),result.end(),[i](const SharpView& v){return v.hypothesis == 61+i;}))
            continue;
        SharpView v{backProject(raw,drafts[i])};
        v.hypothesis = 71+i;
        if (!assessDirectional(raw,v)) continue;
        if (!result.empty() && !differentShutterViews(result.front().image,v.image)) continue;
        result.push_back(std::move(v));
    }
    return result;
}


namespace {
Mat accentLines(const Mat& phase) {
    bool ignored;
    const Mat input = normalizedInput(phase,ignored), y = luma(cast(input,CV_32F));
    const Mat dark = smooth(y,6.)-smooth(y,1.15);
    Mat spread;
    cv::sqrt(boxAverage(dark.mul(dark),29)+7.,spread);
    const Mat line = cv::min(26.,cv::max(0.,dark-1.1*spread));
    const Mat correction = .75*band(y,3.,10.)-.76*dark-1.7*line;
    return cast(cast(input,CV_32F)+color(cv::min(23.,cv::max(-34.,correction))),CV_8U);
}

struct Ridge { double row, width, confidence; };

std::vector<Ridge> eyeRidges(const Mat& y) {
    const Mat dark = cv::max(0.,cv::min(55.,smooth(y,8.)-smooth(y,1.3)-1.));
    Mat power;
    blur(dark.mul(dark),power,{29,1});
    std::vector<Ridge> result;
    for (int i = 0; i < y.cols; ++i) {
        double total = .0001, position = 0., variance = 0.;
        for (int j = 212; j < 268; ++j) {
            const double offset = (j-241.)/15.;
            const double mass = power.at<float>(j,i)*std::exp(-.5*offset*offset);
            total += mass;
            position += mass*j;
            variance += mass*j*j;
        }
        position /= total;
        result.push_back({position,std::sqrt(std::max(0.,variance/total-position*position)),total/(total+95.)});
    }
    return result;
}

// A narrow eyelid hypothesis. Keep the correction local so a single
// unreliable eye measurement cannot translate the nose or mouth.
Mat ridgeProjection(const Mat& phase,const Mat& draft) {
    const Mat y = luma(cast(phase,CV_32F)), z = luma(cast(draft,CV_32F));
    const auto src = eyeRidges(y), dst = eyeRidges(z);
    Mat offset = Mat::zeros(y.size(),CV_32F), mapX(y.size(),CV_32F), mapY(y.size(),CV_32F);
    for (int j = 0; j < y.rows; ++j) {
        for (int i = 0; i < y.cols; ++i) {
            mapX.at<float>(j,i) = static_cast<float>(i);
            mapY.at<float>(j,i) = static_cast<float>(j);
            if (j < 207 || j > 273) continue;
            const double w = easing((60.-std::min(std::abs(i-192),std::abs(i-320)))/26.)*
                             easing((33.-std::abs(j-240))/15.)*std::sqrt(src[i].confidence*dst[i].confidence);
            const double scale = std::clamp(dst[i].width/3.5,1.18,2.6);
            const double diff = std::clamp(dst[i].row-src[i].row,-9.,9.)+(scale-1.)*(j-src[i].row);
            offset.at<float>(j,i) = static_cast<float>(w*std::clamp(diff,-12.,12.));
        }
    }
    Mat aligned;
    remap(z,aligned,mapX,mapY+smooth(offset,3.),INTER_CUBIC,BORDER_REFLECT_101);
    const Mat a = band(y,1.3,8.), b = band(aligned,1.3,8.);
    const Mat p = boxAverage(a.mul(a),35), q = boxAverage(b.mul(b),35);
    Mat norm, scale;
    cv::sqrt((p+1.2).mul(q+1.2),norm);
    const Mat confidence = cv::min(1.,cv::max(0.,boxAverage(a.mul(b),35)/norm));
    cv::pow((p+2.)/(q+2.),.32,scale);
    scale = cv::min(1.21,cv::max(.36,scale));
    const Mat coarse = scale.mul(band(aligned,3.3,12.))-band(y,3.3,12.);
    const Mat fine = scale.mul(aligned-smooth(aligned,3.3))-(y-smooth(y,3.3));
    Mat delta = Mat::zeros(y.size(),CV_32F);
    for (int j = 0; j < y.rows; ++j) {
        for (int i = 0; i < y.cols; ++i) {
            const double gate = easing((1.31-std::hypot((j-305.)/126.,(i-256.)/149.))/.38)*easing((j-188.)/41.);
            const double w = confidence.at<float>(j,i);
            const double amount = (.55+.45*w)*fine.at<float>(j,i)+.71*gate*(.20+.8*w)*coarse.at<float>(j,i);
            delta.at<float>(j,i) = static_cast<float>(gate*.44*std::clamp(amount,-40.,40.));
        }
    }
    return cast(cast(phase,CV_32F)+color(delta),CV_8U);
}
}

std::vector<SharpView> selectComponents(const Mat& raw, std::vector<SharpView> primary,
                                        const Mat& exposure, const Mat& refined) {
    requireFace(raw);
    requireFace(exposure);
    requireFace(refined);
    SharpView plain{exposure}, fine{refined};
    plain.hypothesis = 81;
    fine.hypothesis = 82;
    const bool usable = assessStructure(raw,plain);
    const bool supported = assessStructure(raw,fine) && fine.replay >= .96;
    if (!usable && !supported) return primary;
    const auto& choice = supported && (!usable || fine.detail > 1.10*plain.detail) ? fine : plain;
    if (choice.detail < 1.6) return primary;
    for (const auto& v : primary) {
        if (differentShutterViews(v.image,choice.image)) continue;
        // Do not display near-duplicates. If there is only one generated
        // interpretation, a much better replay may justify replacing it.
        if (primary.size() == 1 && choice.replay >= .97 &&
            choice.replay-v.replay >= .015 && choice.detail >= .5*v.detail)
            return {choice};
        return primary;
    }
    primary.push_back(choice);
    return primary;
}

// Only a single near-duplicate may be replaced. A proposal that overlaps
// two previously separated appearances cannot stand in for both of them.
std::vector<SharpView> mergeComponent(const Mat& raw, std::vector<SharpView> existing,
                                      SharpView proposed) {
    requireFace(raw);
    if (existing.size()>4) throw std::invalid_argument("Too many prior views.");
    for (const auto& v : existing) requireFace(v.image);
    if (!assessStructure(raw,proposed) || proposed.detail < 1.60) return existing;
    auto conflict = existing.end();
    for (auto it=existing.begin(); it!=existing.end(); ++it) {
        if (differentShutterViews(it->image,proposed.image)) continue;
        if (conflict!=existing.end()) return existing;
        conflict=it;
    }
    if (conflict==existing.end()) {
        if (existing.size()<4) existing.push_back(proposed);
    } else if (proposed.replay>=.97 && proposed.support>=.95 &&
               proposed.replay >= conflict->replay+.015 &&
               proposed.support > conflict->support &&
               proposed.detail >= .55*conflict->detail) {
        *conflict=proposed;
    }
    return existing;
}

std::vector<SharpView> SharpGenerator::combinedRecall(const Mat& raw, ov::InferRequest& motion) {
    auto selected = trajectory(raw,motion,true);
    if (tinted(raw) || mean(luma(cast(raw,CV_32F))(toneRegion))[0] > 145.) return selected;
    const auto ends = componentPair(raw,motion);
    const Mat phase = componentExposure(raw,motion,false);
    const Mat draft = decode(encode(accentLines(phase)));
    auto choices = selectComponents(raw,{},ends[0],ridgeProjection(phase,draft));
    if (!choices.empty()) selected=mergeComponent(raw,std::move(selected),choices.front());
    // Time reversal leaves the observation unchanged. Test the opposite
    // end as well, without giving it a separate slot for minor changes.
    SharpView reverse{ends[1]};
    reverse.hypothesis=83;
    return mergeComponent(raw,std::move(selected),reverse);
}

std::vector<SharpView> SharpGenerator::components(const Mat& raw, ov::InferRequest& motion) {
    requireFace(raw);
    auto primary = reflectance(raw);
    // Colour-clipped or overexposed captures need the lighting correction
    // above. A raw-colour alternative here can undo that correction.
    if (tinted(raw) || mean(luma(cast(raw,CV_32F))(toneRegion))[0] > 145.) return primary;
    const Mat phase = componentExposure(raw,motion,false);
    const Mat strong = componentExposure(raw,motion,true);
    const Mat draft = decode(encode(accentLines(phase)));
    return selectComponents(raw,std::move(primary),strong,ridgeProjection(phase,draft));
}

std::vector<SharpView> SharpGenerator::motion(const Mat& raw, const Mat& combined, const Mat& guide) {
    requireFace(raw);
    requireFace(combined);
    requireFace(guide);
    const Mat draft = decode(encode(prepare(combined, false)));
    const Mat base = luma(cast(combined, CV_32F)), generated = luma(cast(draft, CV_32F));
    auto scale = [](const Mat& p) -> Mat {
        Mat q = band(p, 3., 14.), e;
        cv::sqrt(boxAverage(q.mul(q), 37) + .7, e);
        return e + 3.;
    };
    const Mat gain = cv::max(.26, cv::min(1.18, scale(base) / scale(generated)));
    Mat correction = clip(gain.mul(generated - smooth(generated, 9.)) - (base - smooth(base, 9.)), 46.);
    for (int y = 0; y < correction.rows; ++y) {
        auto* row = correction.ptr<float>(y);
        for (int x = 0; x < correction.cols; ++x) {
            const double radius = std::hypot((x-256)/145., (y-300)/133.);
            row[x] *= static_cast<float>(std::clamp((1.32 - radius)/.36, 0., 1.));
        }
    }
    SharpView face{cast(cast(combined, CV_32F) + color(correction), CV_8U)}, observation{guide};
    face.hypothesis = 51;
    observation.hypothesis = 52;
    std::vector<SharpView> views;
    if (assessStructure(raw, face)) views.push_back(face);
    if (assessStructure(raw, observation) && (views.empty() || differentShutterViews(face.image, guide)))
        views.push_back(observation);
    return views;
}

std::vector<SharpView> SharpGenerator::lighting(const Mat& raw, const std::vector<Mat>& guides) {
    requireFace(raw);
    if (inEdgeDomain(raw))
        return edges(raw,guides);
    if (guides.empty() || guides.size()>4)
        throw std::invalid_argument("Expected one to four exposure guides.");
    for (const auto& guide : guides)
        requireFace(guide);
    std::vector<Mat> drafts{decode(encode(prepare(raw,false)))};
    for (size_t i=0; i<2; ++i) {
        const Mat& anchor = guides[std::min(i,guides.size()-1)];
        Mat guide = expose(raw,anchor,i!=0);
        Mat transform = getRotationMatrix2D(Point2f(256,280),0.,i==0 ? 1.055 : .94);
        Mat input;
        warpAffine(guide,input,transform,guide.size(),INTER_CUBIC,BORDER_REFLECT_101);
        if (!i)
            flip(input,input,1);
        Mat output = decode(encode(input));
        if (!i)
            flip(output,output,1);
        Mat restored;
        warpAffine(output,restored,transform,guide.size(),INTER_CUBIC|WARP_INVERSE_MAP,BORDER_REFLECT_101);
        drafts.push_back(restored);
    }
    return lightCandidates(raw,drafts);
}

// An extra near-duplicate cannot cover a second facial appearance.
// Consider changing a slot in place, preserving both temporal states.
std::vector<SharpView> refineGradientPair(const Mat& raw, const Mat& draft,
                                          const std::vector<SharpView>& original) {
    requireFace(raw);
    requireFace(draft);
    // Leave direct hypotheses and the exactly preserved temporal differences
    // of the shared-offset pair untouched.
    if (original.size() != 2 || original[0].hypothesis != 1 || original[1].hypothesis != 2)
        return original;
    Mat grid, weight;
    faceGrid(raw.size(), grid, weight, true);
    const Mat source = luma(cast(draft, CV_32F));
    std::array<std::array<SharpView, 2>, 2> options{};
    for (int i = 0; i < 2; ++i) {
        SharpView anchor = original[i];
        requireFace(anchor.image);
        double minimum;
        assess(raw, anchor, true, &minimum);
        Mat base = cast(anchor.image, CV_32F), y = luma(base), aligned;
        const Mat flow = smooth(correspondence(y, source, grid), 2.3);
        remap(source, aligned, grid + .87*flow, noArray(), INTER_CUBIC, BORDER_REFLECT_101);
        const auto deltas = gradientCorrections(y, aligned);
        for (int j = 0; j < 2; ++j) {
            SharpView next{cast(base + color(weight.mul(clip(deltas[j], 48.))), CV_8U)};
            double weakest;
            if (assess(raw, next, false, &weakest) && weakest > minimum &&
                next.replay > anchor.replay && next.support > anchor.support &&
                next.detail > anchor.detail) {
                next.hypothesis = 21 + i + 10*j;
                options[i][j] = std::move(next);
            }
        }
    }

    // Prefer changing one endpoint and try the milder transfer first.
    // A single changed view still has to replay the entire exposure.
    constexpr int order[][2]{{0,-1},{-1,0},{1,-1},{-1,1},{0,0},{0,1},{1,0},{1,1}};
    for (auto& choice : order) {
        const auto& left = choice[0] < 0 ? original[0] : options[0][choice[0]];
        const auto& right = choice[1] < 0 ? original[1] : options[1][choice[1]];
        if (left.image.empty() || right.image.empty() ||
            !differentShutterViews(left.image, right.image))
            continue;
        SharpView joint;
        addWeighted(left.image, .5, right.image, .5, 0., joint.image);
        if (assess(raw, joint))
            return {left, right};
    }
    return original;
}

std::vector<SharpView> SharpGenerator::gradients(const Mat& raw, const std::vector<Mat>& guides) {
    requireFace(raw);
    if (!inEdgeDomain(raw))
        return lighting(raw, guides);
    const Mat draft = decode(encode(prepare(raw, false)));
    return refineGradientPair(raw, draft, edgeCandidates(raw, guides, draft));
}

std::vector<SharpView> SharpGenerator::edges(const Mat& raw, const std::vector<Mat>& guides) {
    requireFace(raw);
    if (guides.empty() || guides.size() > 4)
        throw std::invalid_argument("Expected one to four exposure guides.");
    for (const auto& guide : guides)
        requireFace(guide);
    if (!inEdgeDomain(raw))
        return shutter(raw, guides);
    const Mat draft = decode(encode(prepare(raw, false)));
    return edgeCandidates(raw, guides, draft);
}

// The two corrections share one integer offset. This prevents borrowing
// generated detail from cancelling an expression present only at one end.
static void sharedOffset(const Mat& raw, const Mat& draft, SharpView& a, SharpView& b) {
    Mat x = edgePortrait(raw, a.image, draft, false);
    Mat y = edgePortrait(raw, b.image, draft, false);
    const Mat dx = luma(cast(x, CV_32F)) - luma(cast(a.image, CV_32F));
    const Mat dy = luma(cast(y, CV_32F)) - luma(cast(b.image, CV_32F));
    Mat left = a.image.clone(), right = b.image.clone();
    for (int r = 0; r < raw.rows; ++r) {
        auto* p = left.ptr<Vec3b>(r);
        auto* q = right.ptr<Vec3b>(r);
        for (int c = 0; c < raw.cols; ++c) {
            int low = -255, high = 255;
            for (int i = 0; i < 3; ++i) {
                low = std::max(low, -std::min(int(p[c][i]), int(q[c][i])));
                high = std::min(high, 255-std::max(int(p[c][i]), int(q[c][i])));
            }
            // Saturation limits are shared by all six colour samples.
            const int shift = std::clamp(cvRound(.5f*(dx.at<float>(r,c)+dy.at<float>(r,c))), low, high);
            for (int i = 0; i < 3; ++i) {
                p[c][i] = static_cast<uchar>(p[c][i]+shift);
                q[c][i] = static_cast<uchar>(q[c][i]+shift);
            }
        }
    }
    SharpView first{left}, second{right};
    assess(raw, first, true);
    assess(raw, second, true);
    const double original = .5*(a.detail+b.detail);
    const double recovered = .5*(first.detail+second.detail);
    if (std::min(first.detail, second.detail) < .85 || recovered <= original ||
        (original >= 1. && recovered < 1.25*original) ||
        first.replay+second.replay <= a.replay+b.replay ||
        first.support+second.support <= a.support+b.support ||
        !differentShutterViews(left, right))
        return;
    SharpView joint;
    addWeighted(left,.5,right,.5,0.,joint.image);
    if (!assess(raw, joint))
        return;
    first.hypothesis = 11;
    second.hypothesis = 12;
    a = std::move(first);
    b = std::move(second);
}

std::vector<SharpView> edgeCandidates(const Mat& raw, const std::vector<Mat>& guides, const Mat& draft) {
    requireFace(raw);
    requireFace(draft);
    if (guides.empty() || guides.size() > 4)
        throw std::invalid_argument("Expected one to four exposure guides.");
    for (const auto& guide : guides)
        requireFace(guide);

    SharpView direct{fitPortrait(raw, draft, true)};
    const bool hasDirect = assess(raw, direct);

    std::vector<SharpView> pool;
    for (size_t i = 0; i < guides.size(); ++i) {
        SharpView v{guides[i]};
        v.hypothesis = static_cast<int>(i) + 1;
        // Accepted exposure states have already passed the trajectory
        // check. Record static scores even for an endpoint in motion.
        const bool stable = assess(raw, v, true);
        if (guides.size() > 1 || stable)
            pool.push_back(v);
    }
    if (pool.size() >= 2) {

        sharedOffset(raw, draft, pool[0], pool[1]);
        if (pool[0].hypothesis == 11) {
            for (size_t i = 2; i < pool.size(); ++i) {
                if (!differentShutterViews(pool[0].image, pool[i].image) ||
                    !differentShutterViews(pool[1].image, pool[i].image))
                    pool[i].image.release();
            }
            std::erase_if(pool, [](const SharpView& v) { return v.image.empty(); });
        }
    }
    if (hasDirect && std::all_of(pool.begin(), pool.end(), [&](const SharpView& v) {
            return differentShutterViews(v.image, direct.image);
        }))
        pool.push_back(direct);
    return pool;
}

std::vector<SharpView> SharpGenerator::shutter(const Mat& raw, const std::vector<Mat>& guides) {
    requireFace(raw);
    if (guides.empty() || guides.size() > 4)
        throw std::invalid_argument("Expected one to four shutter guides.");
    for (const auto& guide : guides)
        requireFace(guide);
    // Estimate credible detail once from the observation. A sharp draft
    // must not supply the target energy for its own validation.
    auto levels = predictLevels(luma(cast(raw, CV_32F)));
    std::vector<SharpView> pool;
    for (size_t i = 0; i <= guides.size(); ++i) {
        Mat anchor;
        if (i)
            addWeighted(guides[i-1], .78, raw, .22, 0., anchor);
        else
            anchor = raw;
        Mat input = prepare(anchor, false);
        if (i % 2)
            flip(input, input, 1);
        Mat draft = decode(encode(input));
        if (i % 2)
            flip(draft, draft, 1);
        SharpView view{project(anchor, draft, &levels)};
        view.hypothesis = static_cast<int>(i);
        if (assess(raw, view))
            pool.push_back(std::move(view));
    }
    std::vector<unsigned> edges(pool.size());
    std::vector<double> quality;
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& a = pool[i];
        quality.push_back(a.replay + a.support + .10 * std::log1p(std::min(4., a.detail)));
        for (size_t j = 0; j < i; ++j) {
            if (differentShutterViews(a.image, pool[j].image)) {
                edges[i] |= 1u << j;
                edges[j] |= 1u << i;
            }
        }
    }
    std::vector<SharpView> chosen;
    for (int i : compatibleSet(edges, quality))
        chosen.push_back(pool[i]);
    return chosen;
}

std::vector<SharpView> SharpGenerator::fitted(const cv::Mat& raw, const cv::Mat& endpoint, bool calibrated) {
    requireFace(raw);
    requireFace(endpoint);
    Mat first = decode(encode(prepare(raw, false)));
    Mat mixed = cast(.86*cast(endpoint, CV_32F) + .14*cast(raw, CV_32F), CV_8U);
    Mat other;
    flip(prepare(mixed, true), other, 1);
    Mat second = decode(encode(other));
    flip(second, second, 1);
    if (calibrated) {
        const auto levels = predictLevels(luma(cast(raw,CV_32F)));
        return selectFitted(raw, {project(raw,first,&levels), project(raw,second,&levels)});
    }
    return selectFitted(raw, {fitPortrait(raw, first), fitPortrait(raw, second)});
}
} // namespace portrait_moments
