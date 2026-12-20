#include "sharp_views.h"
#include "level_model.h"

#include <opencv2/imgproc.hpp>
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

bool assess(const Mat& raw, SharpView& view) {
    const Rect regions[]{{139,209,108,62}, {265,209,108,62}, {208,271,96,76}, {181,336,150,74}};
    Mat x = cast(luma(raw), CV_32F), y = cast(luma(view.image), CV_32F);
    Mat a = band(x, 4., 16.), b = band(y, 4., 16.);
    view.support = 0.;
    for (const Rect& area : regions) {
        const double value = correlation(a(area), b(area));
        if (value < .75)
            return false;
        view.support += .25*value;
    }
    view.detail = deviation(band(y,.65,2.2)(Rect(134,180,242,219)));
    if (view.support < .85 || view.detail < .85)
        return false;

    Mat ellipse = Mat::zeros(x.size(), CV_8U);
    for (int i = 0; i < x.rows; ++i) {
        auto* row = ellipse.ptr<uchar>(i);
        for (int j = 0; j < x.cols; ++j) {
            const double u = (j-256)/122., v = (i-306)/113.;
            row[j] = u*u + v*v < 1. ? 255 : 0;
        }
    }
    Mat target = band(luma(cast(raw, CV_32F)), 2., 12.);
    Mat guess = luma(cast(view.image, CV_32F));
    view.replay = -1.;
    for (int sigma = 0; sigma <= 10; ++sigma) {
        Mat observed = sigma ? smooth(guess, sigma) : guess;
        view.replay = std::max(view.replay, correlation(target, band(observed, 2., 12.), ellipse));
    }
    return view.replay >= .90;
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

Mat project(const Mat& raw, const Mat& draft, const std::array<Mat,4>* levels) {
    requireFace(raw);
    requireFace(draft);
    Mat p = luma(cast(raw, CV_32F)), gray = luma(cast(draft, CV_32F));
    Mat grid(raw.size(), CV_32FC2), weight(raw.size(), CV_32F);
    for (int i = 0; i < raw.rows; ++i) {
        auto* coords = grid.ptr<Vec2f>(i);
        auto* mask = weight.ptr<float>(i);
        for (int j = 0; j < raw.cols; ++j) {
            coords[j] = Vec2f(float(j), float(i));
            const float t = std::clamp((1.30f-std::hypot((j-256)/150.f, (i-297)/145.f))/.32f, 0.f, 1.f);
            mask[j] = t*t*(3.f-2.f*t);
        }
    }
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
