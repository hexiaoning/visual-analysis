#include "profile_filters.h"
#include "line_coefficients.h"
#include "structure_bank.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace portrait_moments {
namespace {
using namespace cv;
const Rect region(134, 180, 242, 219);

Mat gray(const Mat& p) {
    Mat x, y;
    p.convertTo(x, CV_32F);
    cvtColor(x, y, COLOR_BGR2GRAY);
    return y;
}
Mat smooth(const Mat& x, double s) {
    Mat b;
    GaussianBlur(x, b, {}, s);
    return b;
}
Mat pool(const Mat& x, int side) {
    Mat b;
    blur(x, b, {side, side});
    return b;
}
Mat limit(const Mat& x, double low, double high) {
    return cv::max(low, cv::min(high, x));
}
Mat strength(const Mat& x, int side = 29, double floor = .25) {
    Mat b;
    cv::sqrt(pool(x.mul(x), side)+floor, b);
    return b;
}
Mat band(const Mat& x, double s) {
    return smooth(x, s)-smooth(x, 3.5*s);
}
double detail(const Mat& x) {
    Scalar mean, sd;
    meanStdDev(band(x, .65)(region), mean, sd);
    return sd[0];
}
Mat window() {
    Mat m(512, 512, CV_32F);
    for (int y = 0; y < m.rows; ++y) {
        auto out = m.ptr<float>(y);
        for (int x = 0; x < m.cols; ++x) {
            float w = std::clamp((1.32f-std::hypot((x-256)/159.f, (y-297)/148.f))/.32f, 0.f, 1.f);
            out[x] = w*w*(3.f-2.f*w);
        }
    }
    return m;
}
Mat add(const Mat& p, const Mat& mask, const Mat& v, double bound) {
    Mat delta, x, result;
    cvtColor(mask.mul(limit(v, -bound, bound)), delta, COLOR_GRAY2BGR);
    p.convertTo(x, CV_32F);
    cv::add(x, delta, result, noArray(), CV_8U);
    return result;
}

// A doubled-angle gradient tensor selects the same filter for a stroke
// and its reversal. The two regressions differ in their training targets:
// aligned, edge-weighted short exposures and unregistered short exposures.
Mat baseImage(const Mat& raw, const Mat& x, const Mat& mask) {
    Mat a = smooth(x, .68), b = smooth(x, 2.35), c = smooth(x, 6.);
    const Mat bands[] = {a-b, b-c, c-smooth(x, 13.)};
    const Mat rms[] = {strength(bands[0], 19, .13), strength(bands[1], 31, .42), strength(bands[2], 41, 1.)};
    Mat dx, dy, angle, coherence;
    Sobel(b, dx, -1, 1, 0, 3, .125);
    Sobel(b, dy, -1, 0, 1, 3, .125);
    const Mat xx = pool(dx.mul(dx), 17), yy = pool(dy.mul(dy), 17), cross = pool(dx.mul(dy), 17);
    phase(xx-yy, 2*cross, angle);
    magnitude(xx-yy, 2*cross, coherence);
    Mat fields = Mat::zeros(x.size(), CV_32FC2);
    constexpr int steps[] = {1, 3, 6};
    for (int i = 32; i < 480; ++i) {
        auto row = fields.ptr<Vec2f>(i);
        for (int j = 32; j < 480; ++j) {
            float fine = rms[0].at<float>(i, j), mid = rms[1].at<float>(i, j);
            int index = static_cast<int>(angle.at<float>(i, j)*(4./CV_PI)+.5)%8;
            if (coherence.at<float>(i, j)>.62f*(xx.at<float>(i, j)+yy.at<float>(i, j)+.025f)) index+=8;
            if (fine>.41f*mid+.25f) index+=16;
            Vec2f result(0.f, 0.f);
            for (int k = 0; k < 3; ++k) {
                int n = k*13;
                const float center = bands[k].at<float>(i, j);
                const float norm = rms[k].at<float>(i, j);
                auto take = [&](float value) {
                    for (int z = 0; z < 2; ++z) result[z]+=profileFilters[index][z][n]*(value/norm);
                    ++n;
                };
                take(center);
                for (int v = 0; v <= 2; ++v)
                    for (int u = (v==0 ? 1 : -2); u <= 2; ++u) {
                        int r = v*steps[k], s = u*steps[k];
                        take(.5f*(bands[k].at<float>(i+r, j+s)+bands[k].at<float>(i-r, j-s))-center);
                    }
            }
            row[j] = result*std::sqrt(fine*(fine+.55f*mid)+.25f);
        }
    }
    Mat delta[2];
    split(smooth(fields, .72)-smooth(fields, 5.6), delta);
    auto render = [&](const Mat& z) {
        Mat y = x+z, m = smooth(y, 2.45), high = smooth(y, .75)-m, broad = m-smooth(y, 6.2);
        Mat gain = limit(.71*strength(broad, 25)/strength(high, 25)-.28, 0., 2.);
        return add(raw, mask, z+gain.mul(high)+.22*broad, 50.);
    };
    Mat mixed = render(.55*delta[0]+.45*delta[1]), unregistered = render(delta[1]), out;
    const double w = std::clamp((detail(x)-1.15)/1.6, 0., 1.);
    addWeighted(mixed, 1.-w, unregistered, w, 0., out);
    return out;
}

Mat restoreContrast(const Mat& base, const Mat& mask, double target) {
    const Mat x = gray(base);
    double value = detail(x);
    if (value>=target || value<1.e-5) return base;
    Mat e = band(x, .68);
    const double gain = std::min(2.4, (target/value-1.)*1.74);
    return add(base, mask, gain*e.mul(limit(strength(e)/.95, .15, 1.)), 16.);
}
} // namespace

namespace {
// Sample the strongest of four directions. A dark eyelid or lip boundary
// has two lighter neighbours, unlike the edge of a cast shadow.
void describeLine(const Mat& a, int x, int y, int u, int v, float strength, float band, float* out) {
    float best = -1.f;
    for (const Point& p : {Point(u,0), Point(0,u), Point(v,v), Point(v,-v)}) {
        // Match the training stencil. Smooth along axis-aligned offsets
        // for cardinal samples and across the diagonal for oblique ones.
        auto sample = [&](int step) {
            int i = y + step*p.y, j = x + step*p.x;
            return .5f*a.at<float>(i,j) +
                   .25f*(a.at<float>(i+p.y,j-p.x)+a.at<float>(i-p.y,j+p.x));
        };
        float mid = sample(0), left = sample(-1), right = sample(1);
        float ridge = mid-.5f*(left+right);
        float both = std::max(mid-std::max(left,right), 0.f)+std::min(mid-std::min(left,right), 0.f);
        float score = std::abs(ridge)+.65f*std::abs(both);
        if (score <= best) continue;
        best = score;
        float wide = mid-.5f*(sample(-2)+sample(2));
        float w = std::abs(both)/(std::abs(ridge)+.1f*strength);
        float limited = std::min(std::abs(wide)*.4f,std::abs(ridge));
        float sign = wide > 0 ? 1.f : wide < 0 ? -1.f : 0.f;
        float f[]{band, ridge, both, wide, a.at<float>(y,x)-mid, w*band, w*wide,
                  std::copysign(limited,ridge), sign*std::abs(both), std::max(ridge,0.f), std::min(both,0.f)};
        std::copy_n(f, 11, out);
    }
}

Mat lineField(const Mat& x) {
    Mat a = smooth(x,.85), b = smooth(x,2.4), c = smooth(x,5.4);
    Mat fine = a-b, mid = b-c, low = c-smooth(x,11.);
    Mat r = strength(fine,21,.16), s = strength(mid,33,.48), t = strength(low,47,1.);
    Mat response = Mat::zeros(x.size(), CV_32FC3);
    for (int i=100; i<460; ++i) {
        for (int j=48; j<464; ++j) {
            const float h = r.at<float>(i,j), m = s.at<float>(i,j), l = t.at<float>(i,j);
            float desc[33];
            describeLine(a,j,i,2,2,h,fine.at<float>(i,j),desc);
            describeLine(b,j,i,5,4,m,mid.at<float>(i,j),desc+11);
            describeLine(c,j,i,11,8,l,low.at<float>(i,j),desc+22);
            const float fineRatio = std::clamp(h/(.5f*h+.36f*m+.14f*l),.15f,1.8f);
            const float midRatio = std::clamp(m/l,.15f,1.8f);
            Vec3f value(0,0,0);
            for (int k=0;k<33;++k)
                for (int q=0;q<3;++q)
                    value[q] += desc[k]*(lineCoefficients[k][q]+fineRatio*lineCoefficients[k+33][q]+
                                         midRatio*lineCoefficients[k+66][q]);
            response.at<Vec3f>(i,j) = value;
        }
    }
    return response;
}
} // namespace

Mat lineEstimate(const Mat& raw) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected a 512px BGR portrait.");
    const Mat x = gray(raw);
    Mat f[3];
    split(lineField(x),f);
    const Mat a = smooth(f[0],.54)-smooth(f[0],2.8);
    const Mat b = smooth(f[1],1.)-smooth(f[1],7.);
    const Mat trough = smooth(f[2],.67)-smooth(f[2],3.5);
    const Mat residual = a+.84*(2.*trough-a);
    const Mat image = x+limit(1.5*residual+b+.21*(smooth(x,2.4)-smooth(x,6.)),-36.,36.);
    const Mat ridge = smooth(image,1.)-smooth(image,4.2);
    const Mat fine = smooth(image,.65)-smooth(image,2.2);
    const Mat support = strength(ridge,27,.36);
    const Mat theta = ridge/support;
    const Mat dark = ridge/(1.+.48*theta.mul(theta));
    const Mat boost = limit(.89*support/strength(fine,27,.36)-.25,0.,2.35);
    Mat mask(x.size(),CV_32F);
    for (int i=0;i<512;++i)
        for (int j=0;j<512;++j) {
            float w = std::clamp((1.29f-std::hypot((j-256)/157.f,(i-296)/145.f))/.30f,0.f,1.f);
            mask.at<float>(i,j) = w*w*(3.f-2.f*w);
        }
    return add(raw,mask,image-x+boost.mul(fine)+.93*dark,48.);
}

SharpView lineView(const Mat& raw, const Mat& estimate) {
    if (estimate.type()!=CV_8UC3 || estimate.size()!=Size(512,512))
        throw std::invalid_argument("Expected an aligned line estimate.");
    const auto x = gray(estimate);
    const double initial = detail(x);
    // Restore contrast only on existing strokes. Do not lift an empty
    // patch to the visibility threshold by adding arbitrary texture.
    SharpView v{initial < 1.68 ? restoreContrast(estimate,window(),1.75) : estimate};
    v.hypothesis=141;
    if (!assessStructure(raw,v) || v.detail<1.60) return {};
    return v;
}

namespace {
struct Regions {
    Mat fine, broad, high, middle;
    explicit Regions(const Mat& y) {
        fine = smooth(y,1.45)-smooth(y,5.8);
        broad = smooth(y,3.4)-smooth(y,13.6);
        const Mat low = smooth(y,3.);
        high = y-low;
        middle = low-smooth(y,11.);
    }
};

Mat localAgreement(const Mat& a, const Mat& b) {
    Mat denom;
    cv::sqrt((pool(a.mul(a),27)+.4).mul(pool(b.mul(b),27)+.4),denom);
    return pool(a.mul(b),27)/denom;
}

Mat featuresMask() {
    const Vec4f sites[]{{190,234,54,32},{322,234,54,32},{256,303,46,52},{256,368,76,29}};
    Mat weights(512,512,CV_32F);
    for (int y=0;y<weights.rows;++y) {
        auto row=weights.ptr<float>(y);
        for (int x=0;x<weights.cols;++x) {
            float distance=1.e6f;
            for (const auto& s:sites) {
                const float u=(x-s[0])/s[2], v=(y-s[1])/s[3];
                distance=std::min(distance,u*u+v*v);
            }
            row[x]=std::exp(-distance);
        }
    }
    return weights;
}
} // namespace

// Transfer the finest generated detail around facial features. Wider strokes
// require agreement with both observed lines and independent renderings.
std::vector<SharpView> supportedDetails(const Mat& raw, const std::vector<SharpView>& original,
                                       bool regional) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || original.size()>4)
        throw std::invalid_argument("Expected a 512px BGR portrait and at most four candidates.");
    for (const auto& v:original)
        if (v.image.type()!=raw.type() || v.image.size()!=raw.size() || v.hypothesis<0 || v.hypothesis>=200)
            throw std::invalid_argument("Invalid source view.");
    if (original.size()<2) return original;
    const auto tone=mean(raw(Rect(143,185,227,215)));
    const double brightness=tone[0]*.114+tone[1]*.587+tone[2]*.299;
    if (brightness>145. || (brightness<110. && tone[2]-tone[1]>26.)) return original;
    const Mat base=lineEstimate(raw), y=gray(base);
    Scalar meanValue, sd;
    const Mat observed=smooth(y,.65)-smooth(y,2.2);
    meanStdDev(observed(region),meanValue,sd);
    if (sd[0]>=1.68) return original;
    const Mat sites=featuresMask(), mask=window();
    const Regions source(y);
    std::vector<Regions> drafts;
    for (const auto& v:original) drafts.emplace_back(gray(v.image));
    auto options=original;
    unsigned valid=0;
    for (size_t i=0;i<drafts.size();++i) {
        const auto& p=drafts[i];
        const Mat agreement=limit(.3*localAgreement(source.fine,p.fine)+.7*localAgreement(source.broad,p.broad),0.,1.);
        Mat votes=Mat::zeros(y.size(),CV_32F);
        for (size_t j=0;j<drafts.size();++j)
            if (i!=j) votes+=localAgreement(p.fine,drafts[j].fine);
        Mat joint;
        cv::sqrt(agreement.mul(limit(votes/double(drafts.size()-1),0.,1.)),joint);
        const Mat w=limit(.17+.73*(.6*agreement+.4*joint)+.30*sites,0.,1.);
        const Mat ratio=limit(strength(source.broad,27,.12)/strength(p.broad,27,.12),.65,1.25);
        const Mat shape=.19*w.mul(ratio.mul(p.middle)-source.middle);
        const Mat fine=(.13+.85*sites).mul(p.high-source.high);
        SharpView proposal{add(base,mask,shape+fine,60.)};
        proposal.hypothesis=200+original[i].hypothesis;
        if (!assessStructure(raw,proposal) || proposal.detail<std::max(1.6,.75*original[i].detail) ||
            proposal.replay<original[i].replay || proposal.support<original[i].support) continue;
        valid|=1u<<i;
        options[i]=proposal;
    }

    // A sample may become too similar to a different rendering after fusion.
    // Test all substitutions together, retaining one view for every mode.
    auto best=original;
    double bestGain=.01;
    int cache[4][4][4]{};
    for (unsigned subset=valid;subset;subset=(subset-1)&valid) {
        auto group=original;
        double gain=0.;
        bool ok=true;
        for (size_t i=0;i<group.size() && ok;++i) {
            const bool changed=(subset&(1u<<i))!=0;
            if (changed) {
                group[i]=options[i];
                gain+=group[i].support+group[i].replay-original[i].support-original[i].replay;
            }
            for (size_t j=0;j<i && ok;++j) {
                const int pair=(changed?2:0)+((subset&(1u<<j))?1:0);
                if (!pair) continue;
                auto& state=cache[i][j][pair];
                if (!state) state=differentShutterViews(group[j].image,group[i].image)?1:-1;
                ok=state>0;
            }
        }
        if (ok && gain>bestGain) {
            bestGain=gain;
            best=group;
        }
    }
    if (!regional || !valid) return best;

    // A whole-face correction can erase an alternative eyelid or mouth shape.
    // Keep every accepted correction. For a conflicting one, preserve the
    // draft above or below the nose bridge, with a smooth transition.
    Mat upper(mask.size(), CV_32F);
    for (int y0=0;y0<mask.rows;++y0) {
        const float w0=std::clamp((y0-251.f)/72.f,0.f,1.f);
        upper.row(y0).setTo(1.f-w0*w0*(3.f-2.f*w0));
    }
    for (size_t i=0;i<best.size();++i) {
        if (!(valid&(1u<<i)) || best[i].hypothesis>=200) continue;
        const auto& start=original[i];
        double threshold=start.replay+start.support+.01;
        for (bool keepEyes : {true,false}) {
            Mat blend;
            const Mat part=keepEyes ? upper : Mat(1.f-upper);
            cvtColor(mask.mul(part),blend,COLOR_GRAY2BGR);
            Mat a,b;
            options[i].image.convertTo(a,CV_32F);
            start.image.convertTo(b,CV_32F);
            SharpView attempt;
            cv::add(a,blend.mul(b-a),attempt.image,noArray(),CV_8U);
            attempt.hypothesis=start.hypothesis+(keepEyes?400:600);
            if (!assessStructure(raw,attempt) || attempt.detail<std::max(1.60,.75*start.detail)
                || attempt.replay<start.replay || attempt.support<start.support
                || attempt.support+attempt.replay<=threshold) continue;
            bool separate=true;
            for (size_t j=0;j<best.size() && separate;++j)
                if (j!=i) separate=differentShutterViews(best[j].image,attempt.image);
            if (separate) {
                threshold=attempt.support+attempt.replay;
                best[i]=attempt;
            }
        }
    }
    return best;
}

std::vector<SharpView> profileViews(const Mat& raw, const std::vector<SharpView>& original) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512, 512) || original.size()>4)
        throw std::invalid_argument("Expected an aligned BGR portrait and up to four estimates.");
    for (const auto& v : original)
        if (v.image.size()!=raw.size() || v.image.type()!=raw.type())
            throw std::invalid_argument("Invalid profile guide.");
    const Mat x = gray(raw);
    const auto bgr = mean(raw(region));
    const double brightness = mean(x(region))[0];
    if (brightness>145. || (brightness<110. && bgr[2]-bgr[1]>26.)) return original;

    const Mat mask = window(), base = baseImage(raw, x, mask);
    SharpView v{restoreContrast(base, mask, 2.04)};
    v.hypothesis = 121;
    if (!assessStructure(raw, v) || v.detail<1.60) return original;
    std::vector<SharpView> result{v};
    for (const auto& item : original) {
        if (differentShutterViews(v.image, item.image)) {
            // Do not evict a separate appearance when all slots are full.
            if (result.size() == 4) return original;
            result.push_back(item);
        } else {
            // Keep weak contours at least as strong as the existing view.
            // Strong contours can soften slightly to remove ringing.
            const double floor = std::max(std::min(2., item.detail), .75*item.detail);
            if (v.detail < floor) return original;
        }
    }
    // A prediction close to two different hypotheses does not explain
    // both. Preserve the full original set whenever the replacement
    // would collapse more than one appearance.
    if (result.size() < original.size()) return original;
    return result;
}
} // namespace portrait_moments
