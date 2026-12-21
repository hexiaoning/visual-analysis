#include "exposure_contrast.h"
#include "sharp_views.h"
#include "structure_bank.h"
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace portrait_moments {
namespace {
using namespace cv;
using Pair = std::array<Mat, 2>;
const std::array<Rect, 4> regions{Rect(139, 209, 108, 62), Rect(265, 209, 108, 62), Rect(208, 271, 96, 76),
                                  Rect(181, 336, 150, 74)};
const Rect face(134, 180, 242, 219);

Mat gray(const Mat &im, bool round = true) {
    Mat y, f;
    if (round) {
        cvtColor(im, y, COLOR_BGR2GRAY);
        y.convertTo(f, CV_32F);
        return f;
    }
    im.convertTo(f, CV_32F);
    cvtColor(f, y, COLOR_BGR2GRAY);
    return y;
}

Mat smooth(const Mat &y, double s) {
    Mat out;
    GaussianBlur(y, out, {}, s);
    return out;
}

Mat band(const Mat &y, double a, double b) { return smooth(y, a) - smooth(y, b); }

double contrast(const Mat &x) {
    Scalar mean, sd;
    meanStdDev(x, mean, sd);
    return sd[0];
}

double rms(const Mat &x) { return norm(x) / std::sqrt(static_cast<double>(x.total())); }

// Velocity relative to local edge energy. Restrict the largest change to
// the two regions with strongest relative motion, tapering their boundaries.
Mat motion(const Changes &v, const Mat &y) {
    Mat far, nearView;
    resize(.5 * (v[3] - v[0]), far, y.size(), 0, 0, INTER_CUBIC);
    resize(1.5 * (v[2] - v[1]), nearView, y.size(), 0, 0, INTER_CUBIC);
    Mat speed = .65 * far + .35 * nearView;
    Mat edge = band(speed, .8, 4.);
    auto mag = [](const Mat &field) {
        Mat out;
        boxFilter(field.mul(field), out, -1, {35, 35});
        cv::sqrt(out + 1., out);
        return out;
    };
    Mat ratio = mag(edge) / mag(band(y, .8, 4.));
    std::array<std::pair<double, int>, 4> order;
    for (int i = 0; i < 4; ++i)
        order[i] = {mean(ratio(regions[i]))[0], i};
    std::sort(order.rbegin(), order.rend());
    Mat mask = Mat::zeros(y.size(), CV_32F);
    for (int j = 0; j < 2; ++j)
        mask(regions[order[j].second] + Size(10, 10) - Point(5, 5)).setTo(1.f);
    Mat gain = cv::min(cv::max(.5 / ratio, .7), 3.2);
    Mat detail = .68 * speed + .65 * edge;
    return gain.mul(detail).mul(.40 + .60 * smooth(mask, 10.));
}

// A common integer offset preserves chroma and makes the pair average
// exactly equal to the contrast estimate, including saturated channels.
Pair endpoints(const Mat &mid, const Mat &velocity, double t) {
    Pair out{mid.clone(), mid.clone()};
    for (int y = 0; y < mid.rows; ++y) {
        auto *a = out[0].ptr<Vec3b>(y);
        auto *b = out[1].ptr<Vec3b>(y);
        const auto *v = velocity.ptr<float>(y);
        for (int x = 0; x < mid.cols; ++x) {
            const auto p = a[x];
            int room = std::min({int(p[0]), int(p[1]), int(p[2]), 255 - p[0], 255 - p[1], 255 - p[2]});
            int offset = std::clamp(cvRound(static_cast<float>(t) * v[x]), -room, room);
            for (int c = 0; c < 3; ++c) {
                a[x][c] = static_cast<uchar>(p[c] - offset);
                b[x][c] = static_cast<uchar>(p[c] + offset);
            }
        }
    }
    return out;
}

Mat preview(const Mat &image, Point shift = {}) {
    Mat small, y, f;
    cvtColor(image(Rect(100, 120, 312, 312) + shift), y, COLOR_BGR2GRAY);
    resize(y, small, {78, 78}, 0, 0, INTER_AREA);
    small(Rect(9, 11, 60, 58)).convertTo(f, CV_32F);
    return f;
}

double match(const Mat &ref, const Mat &area, Point &point) {
    Mat scores;
    matchTemplate(area, ref, scores, TM_CCOEFF_NORMED);
    double best;
    minMaxLoc(scores, nullptr, &best, nullptr, &point);
    return best;
}

double distance(const Mat &a, const Mat &b, Rect r) {
    auto similarity = [r](const Mat &x, const Mat &y) {
        Mat patch = x(r), area = y(r + Size(4, 4) - Point(2, 2));
        Point best;
        if (std::min(contrast(patch), contrast(area)) < .5)
            return 1.;
        return match(patch, area, best);
    };
    return 1. - std::max(similarity(a, b), similarity(b, a));
}

bool distinct(const Pair &ends) {
    Mat left = preview(ends[0]), right = preview(ends[1]);
    if (rms(left - right) < 4.)
        return false;
    Mat a = gray(ends[0]), b = gray(ends[1]);
    Mat f = band(a, .8, 4.), g = band(b, .8, 4.);
    Mat h = band(a, 1.6, 7.), j = band(b, 1.6, 7.);
    int changed = 0;
    for (Rect r : regions)
        if (distance(f, g, r) >= .35 && distance(h, j, r) >= .13)
            ++changed;
    if (changed < 2)
        return false;
    Mat p = band(a, 2.5, 10.), q = band(b, 2.5, 10.);
    for (int i = 0; i < 2; ++i) {
        Point best;
        match(p(Rect(128, 180, 256, 227)), q(Rect(112, 164, 288, 259)), best);
        if (rms(preview(ends[i]) - preview(ends[1 - i], best - Point(16, 16))) < 4.)
            return false;
        std::swap(p, q);
    }
    return true;
}

// Check the static blur replay separately from the moving trajectory.
bool replay(const Mat &src, const Mat &guess) {
    Mat mask = Mat::zeros(src.size(), CV_8U);
    for (int y = 194; y < 419; ++y)
        for (int x = 135; x < 378; ++x)
            if ((x - 256.) * (x - 256.) / (122. * 122.) + (y - 306.) * (y - 306.) / (113. * 113.) < 1.)
                mask.at<uchar>(y, x) = 255;
    auto normalize = [&](const Mat &plane) {
        Mat value = band(plane, 2., 12.);
        value -= mean(value, mask);
        value.setTo(0., mask == 0);
        return value;
    };
    Mat ref = normalize(src);
    const double length = norm(ref);
    for (int s = 0; s <= 10; ++s) {
        Mat t = normalize(s ? smooth(guess, s) : guess);
        if (ref.dot(t) >= .60 * std::max(1.e-6, length * norm(t)))
            return true;
    }
    return false;
}

bool supported(const Mat &raw, const Mat &mid, const Pair &ends, const Pair &inner) {
    Mat source = gray(raw);
    Mat coarse = band(source, 4., 16.), integrated = band(gray(mid), 4., 16.);
    Mat structure = band(source, 2.5, 10.);
    const double energy = contrast(band(source, .65, 2.2)(face));
    std::array<Mat, 4> path{gray(ends[0]), gray(inner[0]), gray(inner[1]), gray(ends[1])};
    std::array<Mat, 4> fields;
    for (size_t i = 0; i < 4; ++i)
        fields[i] = band(path[i], 4., 16.);
    std::array<double, 2> agreement{}, moving{};
    std::array<Mat, 2> details{band(path[0], 2.5, 10.), band(path[3], 2.5, 10.)};
    double joint = 0.;
    int stable = 0;
    for (Rect r : regions) {
        Point pos;
        if (std::min(contrast(coarse(r)), contrast(integrated(r))) < .5)
            return false;
        double corr = match(coarse(r), integrated(r), pos);
        if (corr < .90)
            return false;
        joint += corr;
        std::array<Point2d, 4> shifts;
        Point2d centroid;
        for (int i = 0; i < 4; ++i) {
            Mat search = fields[i](r + Size(16, 16) - Point(8, 8));
            if (contrast(search) < .5)
                return false;
            double score = match(coarse(r), search, pos);
            Point delta = pos - Point(8, 8);
            shifts[i] = delta;
            centroid += shifts[i] * .25;
            if (i == 0 || i == 3) {
                int e = i / 3;
                Mat patch = details[e](r + delta);
                if (score < .75 || std::min(contrast(structure(r)), contrast(patch)) < .5)
                    return false;
                double quality = match(structure(r), patch, pos);
                if (quality < .70)
                    return false;
                agreement[e] += score;
                moving[e] += quality;
            }
        }
        bool ordered = norm(centroid) <= 2.;
        for (int i = 1; i < 3; ++i)
            if (norm(shifts[i] - shifts[0] - (shifts[3] - shifts[0]) * (i / 3.)) > 3.)
                ordered = false;
        if (ordered)
            ++stable;
    }
    if (joint < 4 * .93 || stable < 3)
        return false;
    for (int e = 0; e < 2; ++e) {
        if (agreement[e] < 4 * .90 || moving[e] < 4 * .82)
            return false;
        Mat y = gray(ends[e], false);
        double detail = contrast(band(path[3 * e], .65, 2.2)(face));
        Mat noise = y - smooth(y, .7);
        if (detail < std::max(.85, 1.06 * energy) || detail > std::max(7.5, 1.8 * energy) ||
            contrast(noise(face)) > .60 * detail || !replay(gray(raw, false), y))
            return false;
    }
    return true;
}
}

// A single translated crop cannot explain spatially varying head motion.
// Compare small overlapping patches at one common offset for both bands.
// A textureless patch cannot establish an appearance change.
std::array<double, 4> localAppearanceResiduals(const cv::Mat& a, const cv::Mat& b) {
    for (const auto* p : {&a, &b})
        if (p->type() != CV_8UC3 || p->size() != Size(512, 512))
            throw std::invalid_argument("Local comparison requires two aligned 512x512 BGR portraits.");
    struct Bands {
        Mat fine, coarse;
    };
    auto split = [](const Mat& p) {
        Mat y = gray(p, false);
        return Bands{band(y, .8, 4.), band(y, 1.6, 7.)};
    };
    const auto x = split(a), y = split(b);
    auto directed = [](const Bands& src, const Bands& dst, Rect area) {
        constexpr int radius = 28;
        std::array<double, 8> distances{};
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 4; ++i) {
                const Point center(area.x + (2*i+1)*area.width/8, area.y + (2*j+1)*area.height/4);
                const Rect patch(center - Point(18, 17), Size(36, 34));
                if (contrast(src.fine(patch)) < .5 || contrast(src.coarse(patch)) < .5)
                    continue;
                const Rect search = patch + Size(2*radius, 2*radius) - Point(radius, radius);
                Mat f, c;
                matchTemplate(dst.fine(search), src.fine(patch), f, TM_CCOEFF_NORMED);
                matchTemplate(dst.coarse(search), src.coarse(patch), c, TM_CCOEFF_NORMED);
                double best;
                minMaxLoc(.55*f + .45*c, nullptr, &best);
                distances[4*j+i] = std::clamp(1.-best, 0., 1.);
            }
        }
        std::sort(distances.begin(), distances.end());
        return .5*(distances[3]+distances[4]);
    };
    std::array<double, 4> scores{};
    for (size_t i = 0; i < regions.size(); ++i)
        scores[i] = std::min(directed(x, y, regions[i]), directed(y, x, regions[i]));
    return scores;
}

// A whole-face alignment can leave an apparent change when two eyes move
// by different amounts. Require residual structure in at least two regions.
static bool differentAfterAlignment(const Mat& a, const Mat& b) {
    const auto residuals = localAppearanceResiduals(a, b);
    return std::count_if(residuals.begin(), residuals.end(), [](double v) { return v >= .04; }) >= 2;
}

// Tiny texture changes from separate decodes can survive the exposure
// test. Require stronger local evidence before showing two rendered faces.
bool differentShutterViews(const cv::Mat& a, const cv::Mat& b) {
    if (!distinct({a, b}))
        return false;
    const auto residuals = localAppearanceResiduals(a, b);
    return std::count_if(residuals.begin(), residuals.end(), [](double v) { return v >= .10; }) >= 2;
}

namespace {
// Limit the trial displacement to about two pixels. Fit local brightness
// constancy at the resolution of the visible strokes, with a ridge term
// for low-texture regions. Only the magnitude matters, not time order.
double spanScale(const Mat& y, const Mat& drift) {
    auto pool=[](const Mat& a) {
        Mat b;
        blur(a,b,{57,57});
        return b;
    };
    Mat x1,x2;
    const Mat a=smooth(y,4.), h=smooth(drift,4.);
    Sobel(a,x1,-1,1,0,3,.125);
    Sobel(a,x2,-1,0,1,3,.125);
    const Mat xx=pool(x1.mul(x1))+.033, yy=pool(x2.mul(x2))+.033;
    const Mat xy=pool(x1.mul(x2)), xt=pool(x1.mul(h)), yt=pool(x2.mul(h));
    const Mat det=xx.mul(yy)-xy.mul(xy);
    auto component=[&](const Mat& n) {
        Mat result=cv::max(-10.,cv::min(10.,smooth(n/det,9.)));
        return result;
    };
    Mat speed;
    magnitude(component(xt.mul(yy)-yt.mul(xy)),component(yt.mul(xx)-xt.mul(xy)),speed);
    return std::min(.95,2.2/(mean(speed(face))[0]+.05));
}

Mat addLuma(const Mat& base,const Mat& change) {
    Mat value,bgr;
    cvtColor(change,bgr,COLOR_GRAY2BGR);
    cv::add(base,bgr,value,noArray(),CV_8U);
    return value;
}

// Selectively lift high frequencies where the local gradients have
// a dominant direction. A flat or weak estimate can still be rejected.
Mat liftContours(const Mat& p,const Mat& mask) {
    const Mat y=gray(p,false), low=smooth(y,.9);
    const Mat mid=low-smooth(y,4.4), high=band(y,.7,2.8);
    Mat energy;
    blur(mid.mul(mid),energy,{13,13});
    cv::sqrt(energy+.12,energy);
    Mat flat=energy(face).clone();
    auto start=flat.ptr<float>();
    auto cut=start+static_cast<size_t>(.96*(flat.total()-1));
    std::nth_element(start,cut,start+flat.total());
    const Mat weight=cv::min(energy/std::max(2.f,*cut),1.);
    Mat dx,dy,xx,yy,xy;
    Sobel(low,dx,-1,1,0,3,.125);
    Sobel(low,dy,-1,0,1,3,.125);
    blur(dx.mul(dx),xx,{11,11});
    blur(dy.mul(dy),yy,{11,11});
    blur(dx.mul(dy),xy,{11,11});
    Mat gap;
    magnitude(xx-yy,2.*xy,gap);
    const Mat gain=gap/(xx+yy+.03);
    const Mat signal=gain.mul(weight.mul(weight)).mul(high);
    auto render=[&](double v) { return addLuma(p,mask.mul(cv::max(-20.,cv::min(20.,v*signal)))); };
    double lo=0.,hi=2.;
    for (int i=0;i<7;++i) {
        const double v=.5*(lo+hi);
        if (contrast(band(gray(render(v)),.65,2.2)(face))<1.625) lo=v;
        else hi=v;
    }
    return render(hi);
}
Mat portraitWindow(Size size) {
    Mat mask(size,CV_32F);
    for (int j=0;j<mask.rows;++j)
        for (int i=0;i<mask.cols;++i) {
            const float w=std::clamp((1.32f-std::hypot((i-256)/159.f,(j-297)/148.f))/.32f,0.f,1.f);
            mask.at<float>(j,i)=w*w*(3.f-2.f*w);
        }
    return mask;
}
} // namespace

// Measure motion on the coarse band and check the finer strokes at the
// very same offset. A second independent search could hide a misplaced eye.
double motionAgreement(const Mat& raw, const std::array<Mat, 4>& views) {
    auto validate = [](const Mat& p) {
        if (p.type() != CV_8UC3 || p.size() != Size(512, 512))
            throw std::invalid_argument("Motion replay requires aligned 512px BGR portraits.");
    };
    validate(raw);
    const Mat source = gray(raw, false);
    const Mat reference = band(source, 4., 16.), strokes = band(source, 2., 10.);
    std::array<Mat, 4> coarse, fine;
    for (int i = 0; i < 4; ++i) {
        validate(views[i]);
        const Mat y = gray(views[i], false);
        coarse[i] = band(y, 4., 16.);
        fine[i] = band(y, 2., 10.);
    }
    const Mat average = (coarse[0] + coarse[3] + 2. * (coarse[1] + coarse[2])) / 6.;
    std::array<double, 4> broad{}, narrow{};
    double joint = 0.;
    int stable = 0;
    constexpr int radius = 16;
    const Point origin(radius, radius);
    for (Rect r : regions) {
        Point pos;
        if (std::min({contrast(reference(r)), contrast(strokes(r)), contrast(average(r))}) < .5)
            return 0.;
        const double consistency = match(reference(r), average(r), pos);
        if (consistency < .80) return 0.;
        joint += consistency;
        std::array<Point2d, 4> shift;
        Point2d center;
        for (int i = 0; i < 4; ++i) {
            const Mat area = coarse[i](r + Size(2 * radius, 2 * radius) - origin);
            if (contrast(area) < .5) return 0.;
            const double score = match(reference(r), area, pos);
            const Point delta = pos - origin;
            const Mat patch = fine[i](r + delta);
            if (score < .55 || contrast(patch) < .5) return 0.;
            const double detail = match(strokes(r), patch, pos);
            if (detail < .30) return 0.;
            broad[i] += score;
            narrow[i] += detail;
            shift[i] = delta;
            center += shift[i] * .25;
        }
        bool follows = norm(center) <= 3.;
        for (int i = 1; i < 3; ++i)
            if (norm(shift[i] - shift[0] - (shift[3] - shift[0]) * (i / 3.)) > 3.)
                follows = false;
        if (follows) ++stable;
    }
    if (stable < 3 || joint < 4 * .90) return 0.;
    for (int i = 0; i < 4; ++i)
        if (broad[i] < 4 * .78 || narrow[i] < 4 * .60) return 0.;
    return joint / 4.;
}

// Nonlinear motion can violate the straight-line test. Fit one small
// registration error for the integrated exposure, then check each frame
// separately. A good mean alone can hide an unrelated endpoint.
static double burstAgreement(const Mat& raw, const Changes& frames) {
    const Mat y = gray(raw, false);
    const Mat ref = band(y, 4., 16.), texture = band(y, 2., 10.);
    Mat average = Mat::zeros(y.size(), CV_32F);
    for (int i = 0; i < 4; ++i)
        average += gray(frames[i], false) * (i == 0 || i == 3 ? 1./6. : 1./3.);
    auto check = [&](const Mat& image, bool integrated) {
        const Mat coarse = band(image, 4., 16.), fine = band(image, 2., 10.);
        Point pos;
        const int radius = integrated ? 8 : 32;
        const Point origin(radius, radius);
        const auto expanded = face + Size(2*radius, 2*radius) - origin;
        if (match(ref(face), coarse(expanded), pos) < (integrated ? .86 : .64)) return 0.;
        const Point center = pos - origin;
        const int slack = integrated ? 0 : 8;
        double broad = 0., narrow = 0.;
        for (Rect r : regions) {
            const Point start = center - Point(slack, slack);
            const Mat area = coarse(r + start + Size(2*slack, 2*slack));
            if (std::min({contrast(ref(r)), contrast(texture(r)), contrast(area)}) < .5) return 0.;
            const double a = match(ref(r), area, pos);
            const Mat patch = fine(r + start + pos);
            if (a < (integrated ? .78 : .54) || contrast(patch) < .5) return 0.;
            const double b = match(texture(r), patch, pos);
            if (b < (integrated ? .50 : .30)) return 0.;
            broad += a;
            narrow += b;
        }
        if (broad < 4*(integrated ? .90 : .76) || narrow < 4*(integrated ? .72 : .56)) return 0.;
        return broad / 4.;
    };
    const double score = check(average, true);
    if (!score) return 0.;
    for (const Mat& frame : frames)
        if (!check(gray(frame, false), false)) return 0.;
    return score;
}

// Reject a double exposure made solely from shifted copies. Search on a
// sparse grid, then confirm the best explanation on the full face crop.
static bool doubleImage(const Mat& src, const Mat& dst) {
    double best = 1.e30;
    Point offset;
    bool symmetric = false;
    for (int j = -28; j <= 28; ++j) {
        for (int i = -28; i <= 28; ++i) {
            double one = 0., two = 0.;
            for (int y = face.y; y < face.br().y; y += 12) {
                const auto* a = src.ptr<float>(y);
                const auto* plus = src.ptr<float>(y+j);
                const auto* minus = src.ptr<float>(y-j);
                const auto* b = dst.ptr<float>(y);
                for (int x = face.x; x < face.br().x; x += 12) {
                    const double d = 2.*b[x] - plus[x+i];
                    one += (d-a[x])*(d-a[x]);
                    two += (d-minus[x-i])*(d-minus[x-i]);
                }
            }
            if (std::min(one, two) < best) {
                best = std::min(one, two);
                offset = Point(i, j);
                symmetric = two < one;
            }
        }
    }
    return rms(dst(face) - .5*(src(face + offset) + src(symmetric ? face - offset : face))) < 2.;
}

static bool differentBurstViews(const Mat& a, const Mat& b) {
    if (!distinct({a, b}) || !differentAfterAlignment(a, b)) return false;
    const Mat x = gray(a, false), y = gray(b, false);
    return !doubleImage(x, y) && !doubleImage(y, x);
}

static void validateMotion(const Mat& raw, const Changes& changes) {
    if (raw.type() != CV_8UC3 || raw.size() != Size(512, 512))
        throw std::invalid_argument("Invalid exposure image.");
    for (const auto& p : changes)
        if (p.type() != CV_32F || p.size() != Size(192, 192) || !checkRange(p, true, nullptr, -1024., 1024.))
            throw std::invalid_argument("Invalid exposure change.");
}

static std::vector<SharpView> selectMotion(const Mat& raw, const Changes& frames, bool useMotion,
                                           const std::vector<SharpView>& retained = {}, PhaseTrace* trace = nullptr,
                                           bool recall = false, bool adjacent = false) {
    // A middle view may resemble both endpoints even when the endpoints
    // themselves are distinct. Select the entire compatible set at once.
    if (trace) *trace = PhaseTrace{};
    double joint = useMotion ? motionAgreement(raw, frames) : 0.;
    if (!joint && recall) joint = burstAgreement(raw, frames);
    if (!joint && adjacent) joint = adjacentAgreement(raw, frames);
    const auto different = recall ? differentBurstViews : differentShutterViews;
    std::vector<SharpView> pool;
    for (int i : {1, 2, 0, 3}) {
        SharpView view{frames[i]};
        view.hypothesis = i;
        if (trace) {
            trace->views[i] = view;
            trace->views[i].detail = contrast(band(gray(view.image), .65, 2.2)(face));
        }
        if (assessStructure(raw, view) && view.detail >= 1.6) {
            pool.push_back(view);
        } else if (joint > 0.) {
            view.detail = contrast(band(gray(view.image), .65, 2.2)(face));
            if (view.detail < 1.6 || view.detail > 7.5) continue;
            view.support = joint;
            view.hypothesis += 4; // distinguish joint from single-frame support
            pool.push_back(view);
        }
    }
    // Filter before choosing a set so a duplicate cannot knock out a
    // different expression and then itself be removed.
    std::erase_if(pool, [&](const SharpView& item) {
        return std::any_of(retained.begin(), retained.end(), [&](const SharpView& old) {
            return !different(item.image, old.image);
        });
    });
    if (trace) {
        for (const auto& v : pool) {
            const int phase = v.hypothesis % 4;
            trace->eligible[phase] = true;
            trace->views[phase] = v;
        }
    }
    std::vector<unsigned> edges(pool.size());
    std::vector<double> quality;
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& v = pool[i];
        // Prefer individually supported views when the set size is tied.
        quality.push_back(v.hypothesis < 4 ? 1. + v.replay : v.support);
        for (size_t j = 0; j < i; ++j) {
            if (!different(v.image, pool[j].image)) continue;
            edges[i] |= 1u << j;
            edges[j] |= 1u << i;
        }
    }
    std::vector<SharpView> result;
    for (int index : compatibleSet(edges, quality)) {
        result.push_back(pool[index]);
        if (trace) trace->rank[pool[index].hypothesis % 4] = static_cast<int>(result.size());
    }
    return result;
}

std::vector<SharpView> motionViews(const Mat& raw, const Changes& changes, bool useMotion) {
    validateMotion(raw, changes);
    const Mat mask = portraitWindow(raw.size());
    std::array<Mat, 4> frames;
    for (int i = 0; i < 4; ++i) {
        Mat delta;
        resize(changes[i], delta, raw.size(), 0., 0., INTER_CUBIC);
        const Mat offset = mask.mul(cv::max(-68., cv::min(68., delta)));
        Mat estimate = lineEstimate(addLuma(raw, offset));
        const double energy = contrast(band(gray(estimate), .65, 2.2)(face));
        if (energy >= 1.1 && energy < 1.6)
            estimate = liftContours(estimate, mask);
        frames[i] = estimate;
    }
    return selectMotion(raw, frames, useMotion);
}

// The exposure model predicts coarse changes. Condition the residual
// predictor on both the unscaled observation and all four estimates.
// Both temporal orientations share the same data and the same weights.
static std::array<Mat, 4> predictPhases(const Mat& raw, const Changes& changes,
                                        ov::InferRequest& request, bool unordered = false) {
    const Mat y = gray(raw, false);
    const Mat center = y - smooth(y, 9.);
    auto input = request.get_input_tensor();
    if (input.get_shape() != ov::Shape{1, 5, 512, 512} || input.get_element_type() != ov::element::f32 ||
        !input.is_continuous())
        throw std::invalid_argument("Expected one five-plane phase input.");
    auto store = [&](int i, const Mat& value) {
        Mat plane(y.size(), CV_32F, input.data<float>() + i * y.total());
        value.convertTo(plane, CV_32F, 1. / 24.);
    };
    store(0, center);
    Changes prediction;
    for (int pass = 0; pass < (unordered ? 1 : 2); ++pass) {
        for (int i = 0; i < 4; ++i) {
            Mat delta;
            if (unordered) delta = changes[i]; // full-size, already corrected by the temporal model
            else resize(changes[pass ? 3-i : i], delta, raw.size(), 0., 0., INTER_CUBIC);
            store(i + 1, center + delta);
        }
        request.infer();
        auto output = request.get_output_tensor();
        if (output.get_shape() != ov::Shape{1, 4, 512, 512} || output.get_element_type() != ov::element::f32 ||
            !output.is_continuous())
            throw std::runtime_error("Expected four full-resolution phase outputs.");
        for (int i = 0; i < 4; ++i) {
            Mat plane(y.size(), CV_32F, output.data<float>() + (pass ? 3-i : i) * y.total());
            if (!checkRange(plane, true, nullptr, -80., 80.))
                throw std::runtime_error("Non-finite or out-of-range phase output.");
            if (unordered)
                prediction[i] = 24. * plane - center;
            else if (pass == 0)
                prediction[i] = plane.clone();
            else
                prediction[i] = 12. * (plane + prediction[i]) - center;
        }
    }
    return prediction;
}

// Accentuate narrow strokes without driving a shadow or a highlight
// past its local range. Very weak signals can still fail the detail test.
static Mat phaseContours(const Mat& frame, const Mat& mask, double target = 1.72) {
    const Mat y = gray(frame, false);
    const Mat ridge = band(y, .65, 2.65);
    Mat low, high;
    const auto window = getStructuringElement(MORPH_RECT, {13, 13});
    erode(y, low, window);
    dilate(y, high, window);
    const Mat room = .19 * (high - low);
    const Mat lower = cv::max(low - y - room, -27.);
    const Mat upper = cv::min(high - y + room, 27.);
    auto render = [&](double gain) {
        return addLuma(frame, mask.mul(cv::max(lower, cv::min(upper, gain * ridge))));
    };
    auto detail = [](const Mat& p) { return contrast(band(gray(p), .65, 2.2)(face)); };
    const double initial = detail(frame);
    if (initial >= target || initial < .5) return frame;
    double lo = 0., hi = 4.5;
    for (int i = 0; i < 6; ++i) {
        double gain = .5 * (lo + hi);
        if (detail(render(gain)) < target) lo = gain;
        else hi = gain;
    }
    return render(hi);
}

void appendPhasePortraits(std::vector<SharpView>& views, const std::vector<SharpView>& generated) {
    if (views.size() > 4 || generated.size() > 2)
        throw std::invalid_argument("Invalid phase set size.");
    for (const auto& p : generated) {
        if (p.image.type() != CV_8UC3 || p.image.size() != Size(512, 512) ||
            (p.hypothesis != 91 && p.hypothesis != 92))
            throw std::invalid_argument("Expected a checked generative endpoint.");
    }
    for (auto p : generated) {
        if (views.size() >= 4) break;
        if (!(p.detail >= 1.6 && p.detail <= 7.5 && p.replay >= .90 && p.replay <= 1.00001))
            continue;
        if (std::any_of(views.begin(), views.end(), [&](const SharpView& v) {
                return !differentShutterViews(v.image, p.image);
            })) continue;
        p.hypothesis = 8 + 3 * (p.hypothesis - 91);
        views.push_back(p);
    }
}

std::vector<SharpView> phaseViews(const Mat& raw, const Changes& changes, ov::InferRequest& request,
                                  SharpGenerator* generator, PhaseMode mode, PhaseTrace* trace) {
    if (trace && (generator || mode != PhaseMode::Direct))
        throw std::invalid_argument("Only direct phase predictions can be traced.");
    const bool lighting = mode == PhaseMode::Lights;
    const bool supplement = mode == PhaseMode::Supplement;
    if (supplement && !generator)
        throw std::invalid_argument("The supplemental pass needs the direct portrait generator.");
    validateMotion(raw, changes);
    if ((lighting || mode == PhaseMode::Reflected) && !generator)
        throw std::invalid_argument("Lighting hypotheses need a portrait generator.");
    const auto prediction = predictPhases(raw, changes, request);
    const Mat mask = portraitWindow(raw.size());
    std::array<Mat, 4> frames;
    for (int i = 0; i < 4; ++i)
        frames[i] = addLuma(raw, mask.mul(cv::max(-68., cv::min(68., prediction[i]))));
    std::vector<SharpView> base;
    if (!generator || supplement) {
        auto detailed = frames;
        for (auto& frame : detailed) frame = phaseContours(frame, mask);
        base = selectMotion(raw, detailed, true, {}, trace);
        if (!generator || base.size() == 4) return base;
    }
    if (mode == PhaseMode::Reflected) return generator->reflectedPhases(raw, frames.front(), frames.back());
    if (lighting) return generator->phaseLighting(raw, frames.front(), frames.back());
    {
        // Use the predicted displacement, not a second input photo, to
        // condition two independent generative decodes. Recheck against raw.
        const std::vector<Mat> endpoints{frames.front(), frames.back()};
        const auto drafts = generator->generate(raw, endpoints, true);
        const auto generated = finishTrajectory(raw, endpoints, drafts);
        if (!supplement) return generated;
        appendPhasePortraits(base, generated);
    }
    return base;
}

// Choose actual predictions, never an average of different expressions.
// First maximize the number of mutually distinct views. Among tied sets,
// minimize the total cost of representing each eligible time by one view.
std::vector<SharpView> representativePhases(const std::vector<SharpView>& pool) {
    if (pool.size() > 8) throw std::invalid_argument("Expected at most eight exposure predictions.");
    std::array<Mat, 8> coarse, fine;
    std::array<unsigned, 8> conflicts{};
    double cost[8][8]{};
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& pic = pool[i].image;
        if (pic.type() != CV_8UC3 || pic.size() != Size(512, 512))
            throw std::invalid_argument("Invalid exposure prediction.");
        const Mat y = gray(pic, false);
        coarse[i] = band(y, 1.6, 7.);
        fine[i] = band(y, .8, 4.);
        for (size_t j = 0; j < i; ++j) {
            if (!differentShutterViews(pic, pool[j].image)) conflicts[i] |= 1u << j;
            double loss = 0.;
            for (Rect r : regions) {
                const double d = .55 * distance(fine[i], fine[j], r) + .45 * distance(coarse[i], coarse[j], r);
                loss += std::clamp(d, 0., 1.);
            }
            cost[i][j] = cost[j][i] = loss / regions.size();
        }
    }
    std::vector<size_t> best;
    double minimum = 0.;
    for (unsigned mask = 1; mask < (1u << pool.size()); ++mask) {
        std::vector<size_t> kept;
        for (size_t i = 0; i < pool.size(); ++i) {
            if (!(mask & (1u << i))) continue;
            if (mask & conflicts[i]) {
                kept.clear();
                break;
            }
            kept.push_back(i);
        }
        if (kept.empty() || kept.size() < best.size()) continue;
        double loss = 0.;
        for (size_t i = 0; i < pool.size(); ++i) {
            double nearest = 1.;
            for (size_t j : kept) nearest = std::min(nearest, cost[i][j]);
            loss += nearest;
        }
        if (kept.size() > best.size() || loss < minimum) {
            best = kept;
            minimum = loss;
        }
    }
    std::vector<SharpView> result;
    for (size_t i : best) result.push_back(pool[i]);
    return result;
}

std::vector<SharpView> phaseCover(const Mat& raw, const Changes& changes,
                                  ov::InferRequest& primary, ov::InferRequest& alternate) {
    std::vector<SharpView> pool;
    for (int branch : {0, 1}) {
        PhaseTrace trace;
        phaseViews(raw, changes, branch ? alternate : primary, nullptr, PhaseMode::Direct, &trace);
        for (int i = 0; i < 4; ++i) {
            if (!trace.eligible[i]) continue;
            auto v = trace.views[i];
            v.hypothesis += 8 * branch;
            pool.push_back(v);
        }
    }
    return representativePhases(pool);
}

// A second predictor can specialize on exposures missed by the first.
// Validate its trajectory independently, then remove cross-branch repeats
// before selection, so they cannot displace a complementary view.
static std::vector<SharpView> phasePairCore(const Mat& raw, const Changes& changes,
                                 ov::InferRequest& primary, ov::InferRequest& alternate, bool recall,
                                 ov::InferRequest* modes, ModeTrace* trace, bool bankOnly = false) {
    validateMotion(raw, changes);
    const auto mask = portraitWindow(raw.size());
    auto render = [&](const Changes& prediction) {
        Changes frames;
        for (int i = 0; i < 4; ++i) {
            const Mat delta = mask.mul(cv::max(-68., cv::min(68., prediction[i])));
            frames[i] = phaseContours(addLuma(raw, delta), mask);
        }
        return frames;
    };
    const auto first = render(predictPhases(raw, changes, primary));
    auto result = bankOnly ? std::vector<SharpView>{} : selectMotion(raw, first, true);
    if (result.size() == 4 && !recall && !modes) return result;
    const auto guide = predictPhases(raw, changes, alternate);
    const auto second = render(guide);
    auto append = [&](const Changes& frames, int branch, bool extra) {
        if (!extra && result.size() == 4) return;
        for (auto v : selectMotion(raw, frames, true, result, nullptr, extra)) {
            v.hypothesis += branch * 8;
            result.push_back(v);
            if (!extra && result.size() == 4) break;
        }
    };
    if (!bankOnly) append(second, 1, false);
    if (recall) {
        // Freeze the original prefix and reuse exactly the same predictions.
        append(first, 2, true);
        append(second, 3, true);
    }
    if (modes) {
        // These outputs have no temporal order. Never give a weak view
        // credit for agreement obtained by integrating different modes.
        const auto proposals = render(predictPhases(raw, guide, *modes, true));
        if (trace) {
            std::copy(first.begin(), first.end(), trace->temporal.begin());
            std::copy(second.begin(), second.end(), trace->temporal.begin() + first.size());
        }
        if (bankOnly) {
            for (int i = 0; i < 4; ++i) trace->residual.views[i] = SharpView{proposals[i]};
            return {};
        }
        for (auto v : selectMotion(raw, proposals, false, result, trace ? &trace->residual : nullptr)) {
            v.hypothesis += 16;
            result.push_back(v);
        }
    }
    return result;
}

std::vector<SharpView> phasePair(const Mat& raw, const Changes& changes,
                                 ov::InferRequest& primary, ov::InferRequest& alternate, bool recall) {
    return phasePairCore(raw, changes, primary, alternate, recall, nullptr, nullptr);
}

static std::array<float,4> edgeScores(const Mat& picture, const Mat& observed, ov::InferRequest& request) {
    auto input = request.get_input_tensor();
    const int channels = observed.empty() ? 1 : 2;
    if (input.get_shape() != ov::Shape{4,static_cast<size_t>(channels),64,64} ||
        input.get_element_type() != ov::element::f32 || !input.is_continuous())
        throw std::invalid_argument("Expected four 64x64 patches for each judge channel.");
    const Mat y = gray(picture, false);
    const Mat high = y - smooth(y, 9.);
    for (int j = 0; j < 4; ++j) {
        const Rect r = regions[j];
        const Rect patch(r.x + r.width/2 - 32, r.y + r.height/2 - 32, 64, 64);
        for (int ch = 0; ch < channels; ++ch) {
            Mat target(64, 64, CV_32F, input.data<float>() + (j*channels + ch)*4096);
            (ch ? observed : high)(patch).convertTo(target, CV_32F, 1./24.);
        }
    }
    request.infer();
    auto output = request.get_output_tensor();
    if (output.get_shape() != ov::Shape{4,1,1,1} || output.get_element_type() != ov::element::f32 ||
        !output.is_continuous())
        throw std::runtime_error("Expected one score per face region.");
    std::array<float,4> scores;
    std::copy_n(output.data<float>(), 4, scores.begin());
    return scores;
}

// Require broad improvement. Scores are pairwise ranking signals, not probabilities.
double contourAdvantage(const std::array<float,4>& old, const std::array<float,4>& candidate,
                        double oldDetail, double newDetail) {
    if (!std::isfinite(oldDetail) || !std::isfinite(newDetail))
        throw std::invalid_argument("Non-finite detail.");
    int better = 0;
    double gain = 0.;
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(old[i]) || !std::isfinite(candidate[i]))
            throw std::invalid_argument("Non-finite patch score.");
        const double delta = static_cast<double>(candidate[i]) - old[i];
        better += delta > 0.;
        gain += std::clamp(delta, -2., 2.);
    }
    return better >= 3 && gain > .8 && newDetail >= .90*oldDetail ? gain/4. : 0.;
}

void preferCleanModes(const Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                      ov::InferRequest& judge, std::array<std::array<float,4>,12>& scores) {
    if (views.size() > 8 || raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Invalid portrait or selection size.");
    auto id = [](const SharpView& v) { return v.hypothesis / 8 * 4 + v.hypothesis % 4; };
    std::array<bool,12> present{};
    for (const auto& v : views) {
        const int n = id(v);
        if (v.hypothesis < 0 || n >= 12 || present[n])
            throw std::invalid_argument("Invalid portrait slot.");
        present[n] = true;
    }
    struct Swap { size_t slot; SharpView view; double gain; };
    std::vector<Swap> swaps;
    if (bank.temporal.front().empty()) throw std::invalid_argument("Missing prediction bank.");
    Mat observed;
    if (judge.get_input_tensor().get_shape() == ov::Shape{4,2,64,64}) {
        const Mat y = gray(raw, false);
        observed = y - smooth(y, 9.);
    }
    for (int n = 0; n < 12; ++n) {
        const Mat& picture = n < 8 ? bank.temporal[n] : bank.residual.views[n-8].image;
        if (picture.type()!=CV_8UC3 || picture.size()!=raw.size())
            throw std::invalid_argument("Incomplete prediction bank.");
        scores[n] = edgeScores(picture, observed, judge);
        for (float value : scores[n])
            if (!std::isfinite(value)) throw std::runtime_error("Invalid judge output.");
    }
    // A single proposal must stand on its own and may replace just one
    // overlapping selection. It must not straddle two distinct expressions.
    for (int n = 0; n < 12; ++n) {
        if (present[n]) continue;
        // A failed score comparison cannot be rescued by the detail check.
        if (std::none_of(views.begin(), views.end(), [&](const SharpView& old) {
                return contourAdvantage(scores[id(old)], scores[n], 0., 0.) > 0.;
            })) continue;
        SharpView v{n < 8 ? bank.temporal[n] : bank.residual.views[n-8].image};
        v.hypothesis = 8*(n/4) + n%4;
        if (!assessStructure(raw, v) || v.detail < 1.6 || v.detail > 7.5) continue;
        size_t slot = 0, conflicts = 0;
        for (size_t j = 0; j < views.size(); ++j) {
            if (!differentShutterViews(views[j].image, v.image)) {
                slot = j;
                if (++conflicts > 1) break;
            }
        }
        if (conflicts != 1) continue;
        const auto& prev = views[slot];
        const auto gain = contourAdvantage(scores[id(prev)], scores[n], prev.detail, v.detail);
        if (gain > 0.) swaps.push_back({slot, v, gain});
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    std::vector<bool> changed(views.size());
    for (const auto& s : swaps) {
        if (changed[s.slot]) continue;
        bool ok = true;
        for (size_t i = 0; i < views.size(); ++i)
            if (changed[i] && !differentShutterViews(views[i].image, s.view.image)) ok = false;
        if (!ok) continue;
        views[s.slot] = s.view;
        changed[s.slot] = true;
    }
}

// Learn a bounded inverse from this observation only. Coarser copies of
// each face supply the training pairs. Use curvature in four directions
// at two scales so horizontal and vertical blur need not match.
namespace {
using FocusWeights = Vec<double, 8>;
using Curvature = std::array<Mat, 8>;
Curvature curvatures(const Mat& y) {
    Curvature fields;
    for (int k = 0; k < 2; ++k) {
        const Mat blurred = smooth(y, k ? 1.85 : .72);
        const int radius = k ? 3 : 1;
        Mat padded;
        copyMakeBorder(blurred, padded, radius, radius, radius, radius, BORDER_REFLECT_101);
        const Rect center(radius, radius, y.cols, y.rows);
        int n = 4*k;
        for (Point p : {Point(1,0), Point(0,1), Point(1,1), Point(1,-1)}) {
            p *= radius;
            fields[n++] = blurred - .5*(padded(center+p) + padded(center-p));
        }
    }
    return fields;
}

FocusWeights fitFocus(const Mat& image) {
    Matx<double,8,8> gram = Matx<double,8,8>::zeros();
    FocusWeights rhs = FocusWeights::all(0.);
    const Mat target = smooth(image, .55);
    for (double sigma : {1.3, 2.1}) {
        const Mat coarse = smooth(target, sigma);
        const auto fields = curvatures(coarse);
        for (int j = face.y; j < face.br().y; j += 2) {
            for (int i = face.x; i < face.br().x; i += 2) {
                const double error = target.at<float>(j,i) - coarse.at<float>(j,i);
                const double weight = 1./(1. + error*error/144.);
                FocusWeights x;
                for (int n = 0; n < 8; ++n) x[n] = fields[n].at<float>(j,i);
                gram += weight * (x * x.t());
                rhs += (weight * error) * x;
            }
        }
    }
    // A fixed floor handles flat images, while the trace scales the penalty
    // with the energy of the measured contours.
    gram += Matx<double,8,8>::eye() * (500. + .002 * trace(gram));
    return gram.solve(rhs, DECOMP_CHOLESKY);
}

Mat focusResidual(const Mat& frame, const FocusWeights& weights, const Mat& mask) {
    const Mat y = gray(frame, false);
    const auto fields = curvatures(y);
    Mat residual = Mat::zeros(y.size(), CV_32F);
    for (int i = 0; i < 8; ++i) residual += weights[i]*fields[i];
    const double detail = contrast(band(y,.65,2.2)(face));
    const double gain = std::clamp((3.3-detail)/1.6, 0., 1.);
    return mask.mul(cv::max(-15., cv::min(15., gain*residual)));
}
} // namespace

std::array<cv::Mat,4> focusTrajectory(const Mat& raw, const Changes& frames) {
    auto validate = [](const Mat& p) {
        if (p.type() != CV_8UC3 || p.size() != Size(512,512))
            throw std::invalid_argument("Focus requires aligned 512px portraits.");
    };
    validate(raw);
    for (const auto& frame : frames) validate(frame);
    const auto weights = fitFocus(gray(raw,false));
    const Mat mask = portraitWindow(raw.size());
    Changes corrections, output;
    for (int i = 0; i < 4; ++i) corrections[i] = focusResidual(frames[i],weights,mask);
    // Preserve the integrated exposure before RGB clipping and rounding.
    const Mat common = (corrections[0]+corrections[3]+2.*(corrections[1]+corrections[2]))/6.;
    for (int i = 0; i < 4; ++i) output[i] = addLuma(frames[i], corrections[i]-common);
    return output;
}

void focusPortraits(const Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                    std::vector<Mat>* audit) {
    if (views.size() > 8) throw std::invalid_argument("Too many focus candidates.");
    std::array<bool,12> used{};
    for (const auto& v : views) {
        const int slot = v.hypothesis/8*4 + v.hypothesis%4;
        if (v.hypothesis < 0 || slot >= 12 || used[slot] || v.image.type() != CV_8UC3 ||
            v.image.size() != raw.size() || (slot >= 8 && v.hypothesis%8 >= 4))
            throw std::invalid_argument("Invalid focus candidate.");
        used[slot] = true;
    }
    if (audit) audit->clear();
    // Preserve single-frame proposals. A joint proposal may only cite
    // evidence from its own complete, newly checked temporal branch.
    for (int branch = 0; branch < 2; ++branch) {
        Changes frames;
        std::copy_n(bank.temporal.begin() + branch*4, 4, frames.begin());
        const auto focused = focusTrajectory(raw, frames);
        if (audit) audit->insert(audit->end(), focused.begin(), focused.end());
        const double joint = motionAgreement(raw, focused);
        auto compatible = [&](const Mat& p, size_t slot) {
            for (size_t i=0; i<views.size(); ++i)
                if (i!=slot && !differentShutterViews(p,views[i].image)) return false;
            return true;
        };
        for (int phase : {1,2,0,3}) {
            const int slot = 4*branch + phase;
            size_t index = 0;
            while (index < views.size() && views[index].hypothesis != branch*8+phase+4) ++index;
            if (index == views.size() && (used[slot] || views.size()==8)) continue;
            SharpView proposal{focused[phase]};
            proposal.hypothesis = branch*8+phase;
            if (!assessStructure(raw, proposal)) {
                if (!joint) continue;
                proposal.support = joint;
                proposal.hypothesis += 4;
                proposal.detail = contrast(band(gray(proposal.image),.65,2.2)(face));
            }
            if (proposal.detail < 1.6 || proposal.detail > 7.5) continue;
            if (index != views.size() && (proposal.detail < views[index].detail + .06 ||
                (proposal.support && proposal.support + .01 < views[index].support))) continue;
            if (!compatible(proposal.image,index)) continue;
            if (index == views.size()) views.push_back(proposal);
            else views[index] = proposal;
        }
    }
}

static Mat polishPrediction(const Mat& observation, const Mat& draft, const Mat& mask,
                             ov::InferRequest& request) {
    auto input = request.get_input_tensor();
    if (input.get_shape() != ov::Shape{1,2,512,512} || input.get_element_type() != ov::element::f32 ||
        !input.is_continuous())
        throw std::invalid_argument("Expected two 512px detail planes.");
    const Mat y = gray(draft, false);
    const Mat high = y - smooth(y, 9.);
    Mat first(y.size(), CV_32F, input.data<float>());
    Mat second(y.size(), CV_32F, input.data<float>() + y.total());
    observation.convertTo(first, CV_32F, 1./24.);
    high.convertTo(second, CV_32F, 1./24.);
    request.infer();
    auto output = request.get_output_tensor();
    if (output.get_shape() != ov::Shape{1,1,512,512} || output.get_element_type() != ov::element::f32 ||
        !output.is_continuous())
        throw std::runtime_error("Expected one 512px detail result.");
    Mat plane(y.size(), CV_32F, output.data<float>());
    if (!checkRange(plane, true, nullptr, -80., 80.))
        throw std::runtime_error("Invalid detail result.");
    const Mat change = 24.*plane - high;
    return addLuma(draft, mask.mul(cv::max(-22., cv::min(22., change))));
}

void polishPortraits(const Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                      ov::InferRequest& request, std::vector<Mat>* trials) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || views.size()>8)
        throw std::invalid_argument("Expected one aligned portrait and up to eight views.");
    std::array<bool,12> used{};
    for (const auto& v : views) {
        const int n = v.hypothesis/8*4 + v.hypothesis%4;
        if (v.hypothesis < 0 || n >= 12 || used[n] || v.image.type()!=CV_8UC3 || v.image.size()!=raw.size())
            throw std::invalid_argument("Invalid portrait selection.");
        used[n] = true;
    }
    for (const auto& v : bank.residual.views)
        if (v.image.type()!=CV_8UC3 || v.image.size()!=raw.size())
            throw std::invalid_argument("Missing unordered prediction.");
    if (trials) trials->clear();
    const Mat mask = portraitWindow(raw.size());
    const Mat y = gray(raw,false);
    const Mat observation = y - smooth(y,9.);
    auto distinctFromRest = [&](const Mat& picture, size_t skip) {
        for (size_t j = 0; j < views.size(); ++j)
            if (j != skip && !differentShutterViews(picture,views[j].image)) return false;
        return true;
    };
    // A correction never inherits the replay of the old motion sequence.
    // Failed checks leave the old pixels and their original evidence intact.
    for (size_t i = 0; i < views.size(); ++i) {
        auto& old = views[i];
        SharpView v{polishPrediction(observation, old.image, mask, request)};
        if (trials) trials->push_back(v.image);
        if (!assessStructure(raw,v) || v.detail < std::max(1.6,.90*old.detail)) continue;
        if (old.hypothesis%8 < 4 && v.replay + .02 < old.replay) continue;
        if (!distinctFromRest(v.image,i)) continue;
        v.hypothesis = old.hypothesis/8*8 + old.hypothesis%4;
        old = v;
    }
    // Revisit individual residual modes, including cases with no initial hit.
    for (size_t j = 0; j < 4 && views.size() < 8; ++j) {
        if (used[8+j]) continue;
        SharpView v{polishPrediction(observation,bank.residual.views[j].image,mask,request)};
        if (assessStructure(raw,v) && v.detail >= 1.6 && distinctFromRest(v.image,views.size())) {
            v.hypothesis = 16 + static_cast<int>(j);
            views.push_back(v);
        }
    }
}

// Test a group of predictions together. A time sample rejected by a
// stationary blur check can still be part of a supported exposure. The
// weighted sum must be rechecked after every change of the four images.
bool applyMotionDetail(const Mat& raw, const Changes& proposed, int branch,
                       std::vector<SharpView>& views, Changes& accepted) {
    if (branch < 0 || branch > 1 || views.size() > 8)
        throw std::invalid_argument("Invalid temporal detail selection.");
    std::array<bool,12> slots{};
    for (const auto& v : views) {
        const int slot = (v.hypothesis/8)*4 + v.hypothesis%4;
        if (v.hypothesis<0 || slot>=12 || slots[slot] || v.image.type()!=CV_8UC3 ||
            v.image.size()!=raw.size() || (slot>=8 && v.hypothesis%8>=4))
            throw std::invalid_argument("Invalid exposure slot.");
        slots[slot]=true;
    }
    const double trial = motionAgreement(raw,proposed); // also validates all images
    auto selection = views;
    auto timeline = proposed;
    const int first = 8*branch;
    bool restored = false;
    auto compatible = [&](const Mat& p, size_t skip) {
        for (size_t j=0; j<selection.size(); ++j)
            if (j!=skip && !differentShutterViews(p,selection[j].image)) return false;
        return true;
    };
    auto detail = [](const Mat& p) { return contrast(band(gray(p),.65,2.2)(face)); };
    for (size_t j=0; j<selection.size(); ++j) {
        auto& v=selection[j];
        if (v.hypothesis < first+4 || v.hypothesis >= first+8) continue;
        const int i=v.hypothesis%4;
        const double d=detail(proposed[i]);
        if (d>=std::max(1.6,.90*v.detail) && d<=7.5 && compatible(proposed[i],j)) {
            v.image=proposed[i];
            v.detail=d;
        } else {
            // A rejected edit stays at the original position in the
            // exposure, even if the other three edits are retained.
            timeline[i]=v.image;
            restored=true;
        }
    }
    const double score=restored ? motionAgreement(raw,timeline) : trial;
    if (!score) return false;
    for (auto& v : selection) {
        if (v.hypothesis < first+4 || v.hypothesis >= first+8) continue;
        if (score+.01<v.support) return false;
        v.support=score;
    }
    for (int i : {1,2,0,3}) {
        if (selection.size()>=8 || slots[4*branch+i]) continue;
        SharpView v{timeline[i]};
        v.hypothesis=first+i;
        if (!assessStructure(raw,v)) {
            v.hypothesis+=4;
            v.support=score;
            v.detail=detail(v.image);
        }
        if (v.detail>=1.6 && v.detail<=7.5 && compatible(v.image,selection.size()))
            selection.push_back(v);
    }
    views=std::move(selection);
    accepted=timeline;
    return true;
}

void refineInMotion(const Mat& raw, std::vector<SharpView>& views, const ModeTrace& bank,
                    ov::InferRequest& request, std::vector<Mat>* audit) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected a 512px aligned observation.");
    for (const auto& p : bank.temporal)
        if (p.size()!=raw.size() || p.type()!=CV_8UC3)
            throw std::invalid_argument("Incomplete temporal branch.");
    const Mat mask=portraitWindow(raw.size());
    const Mat y=gray(raw,false), observation=y-smooth(y,9.);
    if (audit) {
        audit->clear();
        for (const auto& v : views) audit->push_back(v.image);
    }
    for (int branch=0; branch<2; ++branch) {
        Changes proposed, accepted;
        for (int i=0; i<4; ++i) {
            accepted[i]=bank.temporal[branch*4+i];
            proposed[i]=polishPrediction(observation,accepted[i],mask,request);
        }
        applyMotionDetail(raw, proposed, branch, views, accepted);
        if (audit) audit->insert(audit->end(),accepted.begin(),accepted.end());
    }
}

// When the ends of an exposure have moved far apart, compare consecutive
// predictions to one another, but still compare their integral to the input.
// Estimate translation once on the face, then constrain local deviations.
double adjacentAgreement(const Mat& raw, const Changes& frames) {
    auto planes = [](const Mat& p) {
        if (p.type()!=CV_8UC3 || p.size()!=Size(512,512))
            throw std::invalid_argument("Expected an aligned 512px BGR portrait.");
        const Mat y=gray(p,false);
        return Pair{band(y,4.,16.),band(y,2.,10.)};
    };
    const auto input=planes(raw);
    std::array<Pair,4> path;
    for (int i=0; i<4; ++i) path[i]=planes(frames[i]);
    Pair integrated;
    for (int i=0; i<2; ++i)
        integrated[i]=(path[0][i]+2.*path[1][i]+2.*path[2][i]+path[3][i])/6.;
    auto compare = [](const Mat& reference, const Mat& target, Rect r, Point& offset, int pad) {
        Mat a=reference(r), b=target(r+offset+Size(pad*2,pad*2)-Point(pad,pad));
        if (contrast(a)<.5 || contrast(b)<.5) return -1.;
        Point best;
        double value=match(a,b,best);
        offset+=best-Point(pad,pad);
        return value;
    };
    auto check = [&](const Pair& a, const Pair& b, bool integral, std::array<Point,5>& offsets) {
        Point shift;
        if (compare(a[0],b[0],face,shift,integral ? 8 : 23)<(integral ? .90 : .76)) return 0.;
        offsets[4]=shift;
        double broad=0., narrow=0.;
        for (int i=0; i<4; ++i) {
            Point d=shift;
            const double c=compare(a[0],b[0],regions[i],d,integral ? 0 : 8);
            const double f=compare(a[1],b[1],regions[i],d,0);
            if (c<(integral ? .80 : .55) || f<(integral ? .54 : .32)) return 0.;
            offsets[i]=d;
            broad+=c;
            narrow+=f;
        }
        if (narrow<4*(integral ? .72 : .60) || broad<4*(integral ? .90 : .78)) return 0.;
        return broad/4.;
    };
    std::array<Point,5> shift;
    const double score=check(input,integrated,true,shift);
    if (!score) return 0.;
    std::array<bool,5> bends{};
    for (int i=1; i<4; ++i) {
        const auto previous=shift;
        if (!check(path[i-1],path[i],false,shift)) return 0.;
        if (i>1)
            for (int j=0; j<5; ++j)
                if (norm(shift[j]-previous[j])>6.) bends[j]=true;
    }
    if (bends.back() || std::count(bends.begin(),bends.end(),true)>1) return 0.;
    return score;
}

// Reconsider a lone, static match without presenting near-duplicates as
// multiple hypotheses. The detail floor stays tied to the original slot.
bool preferCentralPhase(const Mat& raw, const Changes& frames, std::vector<SharpView>& views) {
    if (views.size()!=1 || views.front().hypothesis%8>=4) return false;
    const double threshold=views.front().replay+.0001;
    const double floor=std::max(1.6,.85*views.front().detail);
    SharpView best;
    for (int i : {1,2}) {
        SharpView v{frames[i]};
        if (assessStructure(raw,v) && v.detail>=floor && v.replay>threshold && v.replay>=best.replay) {
            v.hypothesis=24+i;
            best=std::move(v);
        }
    }
    if (best.image.empty()) return false;
    views.front()=std::move(best);
    return true;
}

bool balanceCentralPhase(const Mat& raw, const Changes& frames, std::vector<SharpView>& views) {
    auto proposal=views;
    if (!preferCentralPhase(raw,frames,proposal)) return false;
    const auto& original=views.front();
    SharpView mixed;
    cv::addWeighted(original.image,.5,proposal.front().image,.5,0.,mixed.image);
    // Combining nearby estimates can cancel contours. Validate the actual pixels.
    if (!assessStructure(raw,mixed) || mixed.detail<std::max(1.6,.90*original.detail) ||
        mixed.replay<original.replay) return false;
    mixed.hypothesis=proposal.front().hypothesis;
    views.front()=std::move(mixed);
    return true;
}

void appendLocalMotion(const Mat& raw, const Changes& changes, ov::InferRequest& request,
                       std::vector<SharpView>& views, std::vector<Mat>* audit, bool central, bool balance) {
    validateMotion(raw,changes);
    const auto mask=portraitWindow(raw.size());
    auto frames=predictPhases(raw,changes,request);
    for (auto& p : frames) {
        const Mat delta=mask.mul(cv::max(-68.,cv::min(68.,p)));
        p=phaseContours(addLuma(raw,delta),mask);
        if (audit) audit->push_back(p);
    }
    for (auto v : selectMotion(raw,frames,true,views,nullptr,false,true)) {
        if (views.size()>=8) break;
        v.hypothesis+=24;
        views.push_back(v);
    }
    if (balance) {
        if (audit && views.size()==1) audit->push_back(views.front().image);
        balanceCentralPhase(raw,frames,views);
    } else if (central) preferCentralPhase(raw,frames,views);
}

std::vector<SharpView> phaseModes(const Mat& raw, const Changes& changes,
                                  ov::InferRequest& primary, ov::InferRequest& alternate,
                                  ov::InferRequest& modes, ModeTrace* trace, bool bankOnly) {
    if (bankOnly && !trace) throw std::invalid_argument("Prediction export requires a trace.");
    return phasePairCore(raw, changes, primary, alternate, false, &modes, trace, bankOnly);
}

// Estimate an unoriented motion axis from blur anisotropy. Compare
// normalized gradients so that dark areas and smaller scales get a vote.
int weakestPortraitAxis(const Mat& raw) {
    if (raw.type() != CV_8UC3 || raw.size() != Size(512, 512))
        throw std::invalid_argument("Expected a 512x512 BGR portrait.");
    const Mat y = gray(raw);
    std::array<double, 8> score{};
    for (double sigma : {1., 2., 4.}) {
        const Mat low = smooth(y, sigma);
        Mat dx, dy;
        Sobel(low, dx, CV_32F, 1, 0);
        Sobel(low, dy, CV_32F, 0, 1);
        for (Point center : {Point(193,240), Point(281,240), Point(256,304), Point(256,362)}) {
            const Rect box(center - Point(28,28), Size(56,56));
            std::array<double, 8> power{};
            for (int i = 0; i < 8; ++i) {
                const double angle = i * CV_PI / 8;
                power[i] = norm(dx(box) * std::cos(angle) + dy(box) * std::sin(angle), NORM_L1) / box.area();
            }
            const double scale = std::accumulate(power.begin(), power.end(), 0.) / power.size() + 1.e-6;
            for (int i = 0; i < 8; ++i) score[i] += power[i] / scale;
        }
    }
    return static_cast<int>(std::min_element(score.begin(), score.end()) - score.begin());
}

// Training uses short exposures in opposite pairs. Odd responses change
// sign between the two ends. Even responses are shared within each pair.
static Changes directionalFrames(const Mat& raw, const Mat& y, const Mat& mask, int axis,
                                ov::InferRequest* refinement) {
    // Ridge fits on 58 training groups. Columns correspond to outer and
    // inner shutter times. See the round 785 responsefit.py archive.
    constexpr int radii[] = {2, 4, 6, 9, 13, 18, 24};
    constexpr double odd[][2] = {
        {.499576800, .174717724}, {.127814299, .0434711754}, {.433299989, .134751680},
        {.302206462, .158758881}, {.0319079302, .0211760545}, {.0917915921, .0467033575},
        {.0004630250, -.0322517711}};
    constexpr double even[][2] = {
        {.23784784, .29686625}, {.11652680, .19635100}, {-.00280715, .09899769},
        {.13057925, -.12266871}, {-.00043775, -.06925631}, {.03256479, -.01892686},
        {.01015540, -.08682330}, {-.25952471, -.29468822}, {.28572955, .33137628}};
    const Mat source = smooth(y, .85);
    const Mat fine = source - smooth(source, 2.7);
    const Mat broad = source - smooth(source, 6.);
    Mat padded;
    copyMakeBorder(source, padded, 24,24,24,24, BORDER_REFLECT_101);
    Pair skew, center;
    for (int k = 0; k < 2; ++k) {
        skew[k] = Mat::zeros(y.size(), CV_32F);
        center[k] = even[7][k] * fine + even[8][k] * broad;
    }
    const double angle = axis * CV_PI / 8;
    for (int i = 0; i < 7; ++i) {
        const Point d(cvRound(radii[i]*std::cos(angle)), cvRound(radii[i]*std::sin(angle)));
        const Mat p = padded(Rect(Point(24,24)+d, y.size()));
        const Mat n = padded(Rect(Point(24,24)-d, y.size()));
        const Mat shift = .5 * (p-n), bend = .5 * (p+n) - source;
        for (int k = 0; k < 2; ++k) {
            skew[k] += odd[i][k]*shift;
            center[k] += even[i][k]*bend;
        }
    }
    Changes frames;
    for (int i = 0; i < 4; ++i) {
        const int k = std::min(i, 3-i);
        frames[i] = source - y + center[k] + (i < 2 ? -1. : 1.) * skew[k];
    }
    // Reuse the two-pass protocol on full-resolution signed residuals.
    if (refinement) frames = predictPhases(raw, frames, *refinement);
    for (auto& frame : frames) {
        const Mat offset = mask.mul(cv::max(-68., cv::min(68., frame)));
        frame = phaseContours(addLuma(raw, offset), mask, 2.05);
    }
    return frames;
}

std::vector<SharpView> extendMotionAxes(const Mat& raw, std::vector<SharpView> retained,
                                        ov::InferRequest* refinement) {
    const int start = weakestPortraitAxis(raw);
    if (retained.size() > 4) throw std::invalid_argument("Expected at most four primary views.");
    for (const auto& v : retained)
        if (v.image.type() != CV_8UC3 || v.image.size() != raw.size())
            throw std::invalid_argument("Invalid primary view.");
    const Mat y = gray(raw, false), mask = portraitWindow(raw.size());
    for (int step : {0, 4, 2, 6}) {
        const int axis = (start + step) % 8;
        const auto states = directionalFrames(raw, y, mask, axis, refinement);
        for (auto v : selectMotion(raw, states, true, retained)) {
            v.hypothesis += 8 * (axis + 2);
            retained.push_back(v);
            if (retained.size() == 8) return retained;
        }
    }
    return retained;
}

// Change the receptive field of the exposure estimator, not the delivered
// crop. Warp only signed luma changes back to the common 192px grid.
static Mat scaledField(const Mat& field, double scale) {
    const double cx = .5 * field.cols - .5, cy = .56 * field.rows - .5;
    const Matx23d transform(scale, 0., cx*(1.-scale), 0., scale, cy*(1.-scale));
    Mat result;
    warpAffine(field, result, transform, field.size(), INTER_CUBIC, BORDER_REFLECT_101);
    return result;
}

std::vector<SharpView> phaseScales(const Mat& raw, const Changes& changes, ov::InferRequest& exposure,
                                    ov::InferRequest& correction) {
    auto views = phaseViews(raw, changes, correction);
    const Mat mask = portraitWindow(raw.size());
    for (const double scale : {.625, 1.30}) {
        if (views.size() >= 4) break;
        Mat source = scale < 1. ? smooth(raw, .55 / scale) : raw;
        auto fields = inferChanges(scaledField(source, scale), exposure);
        for (auto& field : fields)
            field = scaledField(field, 1. / scale);
        validateMotion(raw, fields);
        const auto estimate = predictPhases(raw, fields, correction);
        std::array<Mat, 4> states;
        for (int i = 0; i < 4; ++i) {
            // The odd component changes sign under time reversal and
            // integrates to zero. Extend the span without boosting shared
            // shadows or fixed edges. Check the actual clipped states.
            const Mat movement = .5 * (estimate[i] - estimate[3-i]);
            const Mat delta = estimate[i] + .55 * movement;
            const Mat offset = mask.mul(cv::max(-68., cv::min(68., delta)));
            states[i] = phaseContours(addLuma(raw, offset), mask, 2.06);
        }
        const auto extra = selectMotion(raw, states, true, views);
        for (auto candidate : extra) {
            if (views.size() >= 4) break;
            candidate.hypothesis += scale < 1. ? 8 : 16;
            views.push_back(candidate);
        }
    }
    return views;
}

std::vector<SharpView> shutterDetails(const Mat& raw,const std::vector<SharpView>& original,
                                      ov::InferRequest& request) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || original.size()>4)
        throw std::invalid_argument("Expected a 512px BGR observation and at most four views.");
    for (const auto& v:original)
        if (v.image.size()!=raw.size() || v.image.type()!=raw.type() || v.hypothesis<0 || v.hypothesis>=800)
            throw std::invalid_argument("Invalid regional view.");
    auto fused=[](const SharpView& v){return v.hypothesis>=200 && v.hypothesis<400;};
    if (original.size()<2 || std::none_of(original.begin(),original.end(),fused)) return original;

    const auto changes=inferChanges(raw,request);
    Changes steps;
    for (int i=0;i<4;++i) resize(changes[i],steps[i],raw.size(),0.,0.,INTER_CUBIC);
    const Mat meanStep=(steps[0]+steps[3]+2.*(steps[1]+steps[2]))/6.;
    const Mat drift=.5*(steps[3]-steps[0]);
    const Mat lines=lineEstimate(raw), y=gray(lines,false);
    const Mat motion=spanScale(y,drift)*cv::max(-18.,cv::min(18.,drift));
    const Mat mask = portraitWindow(raw.size());
    Pair contours;
    const Mat mid=y-gray(raw,false);
    for (int j=0;j<2;++j) {
        const Mat delta=mid+(steps[j*3]-meanStep);
        contours[j]=liftContours(addLuma(raw,mask.mul(cv::max(-68.,cv::min(68.,delta)))),mask);
    }
    auto result=original;
    for (size_t i=0;i<result.size();++i) {
        if (!fused(original[i])) continue;
        auto overlap=[&](const Mat& p) {
            const Mat field=band(gray(p,false),2.,12.);
            double peak=-1.;
            for (size_t j=0;j<result.size();++j) {
                if (i==j) continue;
                const Mat other=band(gray(result[j].image,false),2.,12.);
                Mat corr;
                matchTemplate(field(face),other(face),corr,TM_CCOEFF_NORMED);
                peak=std::max(peak,double(corr.at<float>(0,0)));
            }
            return peak;
        };
        double limit=overlap(original[i].image)-.01;
        auto consider=[&](const Pair& ends,int offset) {
            std::array<SharpView,2> candidates;
            Pair inner;
            Mat average;
            addWeighted(ends[0],.5,ends[1],.5,0.,average);
            for (int j=0;j<2;++j) {
                auto& v=candidates[j];
                v.image=ends[j];
                v.hypothesis=offset+200*j+(original[i].hypothesis%200);
                if (!assessStructure(raw,v) || v.detail<std::max(1.60,.75*original[i].detail)) return;
                addWeighted(ends[j],2./3.,ends[1-j],1./3.,0.,inner[j]);
            }
            SharpView joint{average};
            if (!assessStructure(raw,joint) || !supported(raw,average,ends,inner)) return;
            // Both endpoints are evidence for the same trajectory. At most
            // one can replace the fused view; all other views survive.
            for (const auto& v:candidates) {
                const double value=overlap(v.image);
                if (value>=limit || differentShutterViews(original[i].image,v.image)) continue;
                bool ok=true;
                for (size_t j=0;j<result.size() && ok;++j)
                    if (i!=j) ok=differentShutterViews(result[j].image,v.image);
                if (ok) {
                    result[i]=v;
                    limit=value;
                }
            }
        };
        const Mat diff=gray(original[i].image,false)-y;
        const Mat shape=.65*diff-.55*smooth(diff,6.);
        consider({addLuma(lines,mask.mul(shape-motion)),addLuma(lines,mask.mul(shape+motion))},800);
        consider(contours,1200);
    }
    return result;
}

bool changedRegions(const cv::Mat &a, const cv::Mat &b, std::array<double, 4> &fine) {
    if (!distinct({a, b}) || !differentAfterAlignment(a, b))
        return false;
    auto x = band(gray(a), .8, 4.), y = band(gray(b), .8, 4.);
    for (size_t i = 0; i < regions.size(); ++i)
        fine[i] = distance(x, y, regions[i]);
    return true;
}


// Separate the time-even component from first-order motion. Reversing the
// shutter order changes the sign of velocity, but not this residual.
static Mat curvature(const Changes& v, const Mat& y) {
    auto expand = [&](const Mat& plane) {
        Mat large;
        resize(plane, large, y.size(), 0., 0., INTER_CUBIC);
        return large;
    };
    auto pool = [](const Mat& plane) {
        Mat avg;
        boxFilter(plane, avg, -1, {39, 39});
        return avg;
    };
    const Mat bend = expand(.25 * ((v[0] + v[3]) - (v[1] + v[2])));
    const Mat velocity = expand(.5 * (v[3] - v[0]));
    const Mat speed = band(velocity, .8, 4.);
    const Mat fine = band(bend, .8, 4.);
    const Mat observed = band(y, .8, 4.);
    // Regress out motion and simple gain together. Otherwise a faded
    // eyelid with a single dark pixel can look like a different expression.
    const Mat xx = pool(speed.mul(speed)) + .05;
    const Mat xy = pool(observed.mul(speed));
    const Mat yy = pool(observed.mul(observed)) + .05;
    const Mat xb = pool(fine.mul(speed));
    const Mat yb = pool(fine.mul(observed));
    const Mat det = xx.mul(yy) - xy.mul(xy);
    const Mat drift = (yy.mul(xb) - xy.mul(yb)) / det;
    const Mat gainChange = (xx.mul(yb) - xy.mul(xb)) / det;
    const Mat residual = fine - smooth(drift, 3.).mul(speed) - smooth(gainChange, 3.).mul(observed);
    const Mat structure = residual - smooth(residual, 3.);
    Mat ratio;
    cv::sqrt((yy + .25) / (pool(residual.mul(residual)) + .04), ratio);
    const Mat gain = cv::min(.55 * ratio, 6.);
    Mat mask = Mat::zeros(y.size(), CV_32F);
    for (const auto& r : regions)
        mask(r + Size(20,20) - Point(10,10)).setTo(1.f);
    return gain.mul(smooth(mask, 13.)).mul(.67 * (residual - smooth(residual, 18.)) + .62 * structure);
}

// Compare to the common calibrated view, before varying any expression.
// A tolerance on each component keeps a strong mouth from hiding lost eyes.
static bool preservesFeatures(const Mat& reference, const Mat& candidate) {
    const Mat view = gray(candidate, false);
    const auto mid = band(reference, 1.6, 7.);
    const auto form = band(view, 1.6, 7.);
    const auto texture = band(view, .65, 2.2);
    const auto base = band(reference, .65, 2.2);
    for (Rect r : regions) {
        if (contrast(form(r)) < .78 * contrast(mid(r)) ||
            contrast(texture(r)) < .80 * contrast(base(r)) ||
            contrast(texture(r)) > 1.65 * std::max(.5, contrast(base(r))))
            return false;
    }
    return true;
}

std::vector<Mat> curvedExposure(const Mat& raw, const Changes& changes) {
    auto views = transportExposure(raw, calibrateExposure(raw, bracketViews(raw, changes)));
    const auto mid = calibrateExposure(raw, {fuseContrast(raw, changes, middleView(raw, changes))}).front();
    const auto y = gray(mid, false);
    const double observed = rms(band(gray(raw, false), 2.5, 10.)(face));
    if (observed < .5 || rms(band(y, 2.5, 10.)(face)) < 1.30 * observed)
        return views;
    const Mat field = curvature(changes, y);
    if (rms(field(face)) < .5)
        return views;
    // The auxiliary pair must jointly replay the exposure and each output
    // must differ from every already accepted view. Keep the first valid
    // amplitude rather than increasing contrast until a score is maximal.
    for (double scale : {1., 1.45, 2., 2.75, 3.75}) {
        auto pair = endpoints(mid, field, scale);
        if (!distinct(pair) || !differentAfterAlignment(pair[0], pair[1]))
            continue;
        if (!supported(raw, mid, pair, endpoints(mid, field, scale / 3.)))
            break;
        const auto previous = views.size();
        for (const auto& candidate : pair) {
            if (!preservesFeatures(y, candidate))
                continue;
            const bool unique = std::all_of(views.begin(), views.end(), [&](const Mat& old) {
                return distinct({old, candidate}) && differentAfterAlignment(old, candidate);
            });
            if (unique)
                views.push_back(candidate);
        }
        if (views.size() != previous)
            break;
    }
    return views;
}

// Estimate and scale the odd part of motion separately for each axis.
// Only the sign relative to the other track matters under exposure reversal.
static Mat componentVelocity(const Mat& view, const Mat& drift) {
    const Mat texture = band(view,.8,4.);
    const Mat edge = band(drift,.8,4.);
    auto energy = [](const Mat& field) {
        Mat result;
        blur(field.mul(field),result,{39,39});
        cv::sqrt(result+.45,result);
        return result;
    };
    const Mat ratio = energy(texture)/energy(edge);
    const Mat gain = cv::min(3.2,cv::max(.45,.55*ratio));
    // Preserve elongated edges where their direction is well constrained.
    const Mat delta = gain.mul(.72*drift+.95*edge);
    return cv::min(32.,cv::max(-32.,delta));
}

std::vector<Mat> exposureStates(const Mat& raw, const Changes& changes, const ComponentTrack& track) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || track.middle.type()!=CV_8UC3 ||
        track.middle.size()!=raw.size() || track.drift.type()!=CV_32F || track.drift.size()!=raw.size() ||
        !checkRange(track.drift,true,nullptr,-1024.,1024.))
        throw std::invalid_argument("Invalid exposure track.");
    const auto original = curvedExposure(raw,changes);
    std::vector<Mat> result;
    auto append = [&](const Mat& candidate) {
        if (result.size()>=4) return;
        for (const auto& p : result)
            if (!differentShutterViews(p,candidate)) return;
        result.push_back(candidate);
    };
    for (const auto& view : original) append(view);
    if (result.size()==4) return result;
    const Mat y = gray(track.middle,false);
    const Mat normal = motion(changes,y);
    Mat scaled = componentVelocity(y,track.drift);
    if (scaled(face).dot(normal(face)) < 0.) scaled = -scaled;
    // Two motion estimates can agree on coarse movement and differ on
    // whether individual facial features are changing. Test the residual
    // as well as the consensus, without access to any short exposure.
    const std::array<Mat,3> fields{.60*normal+.40*scaled, scaled-.55*normal, scaled};
    for (const Mat& field : fields) {
        if (result.size()==4 || rms(field(face)) < .40) continue;
        for (double scale : {1.,1.40,1.95,2.70,3.75}) {
            const Pair pair = endpoints(track.middle,field,scale);
            if (!differentShutterViews(pair[0],pair[1])) continue;
            if (!supported(raw,track.middle,pair,endpoints(track.middle,field,scale/3.))) break;
            for (const Mat& candidate : pair)
                if (preservesFeatures(y,candidate)) append(candidate);
            break;
        }
    }
    return result;
}

std::vector<cv::Mat> bracketViews(const cv::Mat &raw, const Changes &changes) {
    auto mid = fuseContrast(raw, changes, middleView(raw, changes));
    auto y = gray(mid, false);
    double observed = rms(band(gray(raw, false), 2.5, 10.)(face));
    if (observed < .5 || rms(band(y, 2.5, 10.)(face)) < 1.30 * observed)
        return {mid};
    const auto field = motion(changes, y);
    double low = 0.;
    for (double upper : {1.55, 2.5, 3.6, 5.}) {
        auto best = endpoints(mid, field, upper);
        if (!distinct(best)) {
            low = upper;
            continue;
        }
        for (int step = 0; step < 4; ++step) {
            double t = .5 * (low + upper);
            auto trial = endpoints(mid, field, t);
            if (distinct(trial)) {
                upper = t;
                best = trial;
            } else
                low = t;
        }
        if (supported(raw, mid, best, endpoints(mid, field, upper / 3.)) &&
            differentAfterAlignment(best[0], best[1]))
            return {best[0], best[1]};
        break;
    }
    return {mid};
}
}
