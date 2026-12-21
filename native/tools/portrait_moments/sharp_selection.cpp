#include "sharp_views.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <bit>
#include <tuple>
#include <cmath>
#include <limits>

namespace portrait_moments {
using namespace cv;
bool sampleFacePoints(const Mat& image, ov::InferRequest& request, Vec3f view, FacePoints& p) {
    float s = view[0], dx = 127.5f - 256 * s + view[1], dy = 127.5f - 306 * s + view[2];
    Mat patch;
    warpAffine(image, patch, Matx23f(s, 0, dx, 0, s, dy), {256, 256}, INTER_LINEAR, BORDER_REPLICATE);
    auto blob = dnn::blobFromImage(patch, 1. / 127.5, {}, Scalar::all(127.5), false);
    auto input = request.get_input_tensor();
    if (input.get_shape() != ov::Shape{1, 3, 256, 256} ||
        input.get_element_type() != ov::element::f32)
        throw std::invalid_argument("Invalid landmark input.");
    std::copy_n(blob.ptr<float>(), input.get_size(), input.data<float>());
    request.infer();
    auto out = request.get_output_tensor();
    if (out.get_shape() != ov::Shape{1, 98, 2} || out.get_element_type() != ov::element::f32)
        throw std::invalid_argument("Invalid landmark output.");
    auto data = out.data<float>();

    for (int i = 0; i < 98; ++i) {
        p[i] = {((1. + data[2 * i]) * 127.5 - dx) / s, ((1. + data[2 * i + 1]) * 127.5 - dy) / s};
        if (!std::isfinite(p[i].x) || !std::isfinite(p[i].y))
            return false;
    }
    return true;
}

namespace {
constexpr int side = 512;
const Rect face(134, 180, 242, 219);
const std::array<Rect, 4> regions{Rect(139, 209, 108, 62), Rect(265, 209, 108, 62), Rect(208, 271, 96, 76),
                                  Rect(181, 336, 150, 74)};
Mat smooth(const Mat &p, double s) {
    Mat out;
    GaussianBlur(p, out, {}, s);
    return out;
}
Mat band(const Mat &p, double a, double b) { return smooth(p, a) - smooth(p, b); }
Mat bytes(const Mat &p) {
    Mat out;
    p.convertTo(out, CV_8U);
    return out;
}
Mat rgb(const Mat &p) {
    Mat out;
    cvtColor(p, out, COLOR_GRAY2BGR);
    return out;
}
Mat floats(const Mat &p) {
    Mat out;
    p.convertTo(out, CV_32F);
    return out;
}
Mat light(const Mat &p, bool rounded = false) {
    Mat out;
    cvtColor(rounded ? p : floats(p), out, COLOR_BGR2GRAY);
    return rounded ? floats(out) : out;
}
Mat bounded(const Mat &p, double lo, double hi) { return cv::min(hi, cv::max(lo, p)); }
Mat root(const Mat &p) {
    Mat out;
    cv::sqrt(p, out);
    return out;
}
double contrast(const Mat &p) {
    Scalar avg, dev;
    meanStdDev(p, avg, dev);
    return dev[0];
}

Mat align(const Mat &raw, const Mat &estimate) {
    auto half = [](const Mat &x) {
        Mat v = band(light(x), 2., 16.), h;
        resize(bytes(127. + 48. * v / root(smooth(v.mul(v), 9.) + 24.)), h, {256, 256}, 0, 0, INTER_AREA);
        return h;
    };
    Mat flow, large;
    calcOpticalFlowFarneback(half(raw), half(estimate), flow, .5, 3, 19, 3, 7, 1.5, 0);
    resize(flow, large, raw.size());
    Mat lookup = smooth(2. * large, 7.);
    for (int i = 0; i < side; ++i) {
        auto row = lookup.ptr<Vec2f>(i);
        for (int j = 0; j < side; ++j)
            row[j] = row[j] * std::min(1., 8. / std::max(norm(row[j]), .01)) + Vec2f(float(j), float(i));
    }
    Mat out;
    remap(estimate, out, lookup, noArray(), INTER_CUBIC, BORDER_REFLECT_101);
    return out;
}

// Estimate the usual texture energy independently at every location.
Mat energy(const Mat &p, int window) {
    Mat x = band(light(p, true), .8, 3.5), avg;
    boxFilter(x.mul(x), avg, -1, {window, window});
    return root(avg + 1.);
}
Mat medianField(const std::vector<Mat> &energies) {
    if (energies.size() == 1)
        return energies.front();
    Mat med(side, side, CV_32F);
    for (int i = 0; i < side; ++i) {
        auto dst = med.ptr<float>(i);
        for (int j = 0; j < side; ++j) {
            std::array<float, 5> values;
            for (int k = 0; k < 5; ++k)
                values[k] = energies[k].at<float>(i, j);
            std::nth_element(values.begin(), values.begin() + 2, values.end());
            dst[j] = values[2];
        }
    }
    return med;
}
std::vector<Mat> energies(const std::vector<Mat> &pics, int width) {
    std::vector<Mat> out;
    for (const auto &p : pics)
        out.push_back(energy(p, width));
    return out;
}
bool excessive(const Mat &x, const Mat &typical, Rect r) {
    return countNonZero(x(r) > 2. * typical(r)) > .01 * r.area();
}

struct Tone {
    Mat shade, observed, predicted, texture, color, energy;
    Mat render(const Mat &median) const {
        Mat trust = smooth(cv::min(1., 1.55 * median / energy), 4.);
        Mat value = shade + observed + trust.mul(.8 * (predicted - observed) + texture);
        return bytes(rgb(value) + color);
    }
};

struct Scene {
    Mat raw, target, color;
    explicit Scene(const Mat &p) : raw(p) {
        Mat y = light(p), sample = y(Rect(130, 180, 250, 221)).clone();
        auto start = sample.ptr<float>(), middle = start + sample.total() / 2;
        std::nth_element(start, middle, start + sample.total());
        double gamma = std::clamp(std::log(.49) / std::log(std::clamp(*middle / 255., .01, .95)), .56, 1.);
        cv::pow(y / 255., gamma, target);
        target *= 255.;
        color = .25 * smooth(floats(p) - rgb(y), 10.);
    }
    // The control uses conservative edge fusion before texture limiting.
    // It detects hallucinated clusters that smoothing could conceal.
    Mat control(const Mat &draft) const {
        Mat z = align(raw, draft), y = light(z);
        Mat a = band(target, 3., 14.), b = band(y, 3., 14.);
        Mat xx = smooth(a.mul(a), 7.), xy = smooth(a.mul(b), 7.), yy = smooth(b.mul(b), 7.);
        Mat trust = bounded(xy / root((xx + 2.).mul(yy + 2.)), 0., 1.);
        Mat gain = bounded(root((yy + 24.) / (xx + 24.)), .6, 1.3);
        Mat detail = y - smooth(y, 3.);
        Mat value = .55 * smooth(target, 14.) + .45 * smooth(y, 14.) + .64 * gain.mul(a) + .36 * b +
                    detail.mul(.60 + .40 * trust);
        return bytes(rgb(value) + .65 * (floats(z) - rgb(y)) + color);
    }
    Tone estimate(const Mat &draft) const {
        Mat z = align(raw, draft), y = light(z);
        Mat a = band(target, 3., 14.), b = band(y, 3., 14.);
        Mat gain = bounded(root((smooth(a.mul(a), 14.) + 20.) / (smooth(b.mul(b), 14.) + 20.)), .7, 1.7);
        Mat texture = y - smooth(y, 3.);
        texture = texture.mul(root(gain));
        Mat power;
        boxFilter(texture.mul(texture), power, -1, {21, 21});
        return {.8 * smooth(target, 14.) + .20 * smooth(y, 14.),
                a,
                b.mul(gain),
                texture,
                .65 * (floats(z) - rgb(y)) + color,
                root(power + 1.)};
    }
};

// Fit the local exposure on one checkerboard parity and evaluate the other.
// No pixels from a fitted tile may contribute to its own photometric fit.
Mat heldout(const Mat &a, const Mat &b) {
    Mat out(a.size(), CV_32F);
    for (int pass = 0; pass < 2; ++pass) {
        Mat mask(a.size(), CV_32F);
        for (int i = 0; i < a.rows; ++i)
            for (int j = 0; j < a.cols; ++j)
                mask.at<float>(i, j) = ((j / 4 + i / 4) % 2 == pass) ? 1.f : 0.f;
        Mat denom = smooth(mask, 5.);
        auto avg = [&](const Mat &field) -> Mat { return smooth(field.mul(mask), 5.) / denom; };
        Mat ref = avg(a), estimate = avg(b);
        Mat slope = bounded((avg(a.mul(b)) - ref.mul(estimate) + 36.) /
                                (cv::max(0., avg(b.mul(b)) - estimate.mul(estimate)) + 36.),
                            .35, 2.4);
        Mat projection = ref + slope.mul(b - estimate);
        projection.copyTo(out, mask == 0.);
    }
    return out;
}
double correlation(const Mat &a, const Mat &b) {
    if (std::min(contrast(a), contrast(b)) < .5)
        return 0.;
    Mat result;
    matchTemplate(a, b, result, TM_CCOEFF_NORMED);
    return result.at<float>(0, 0);
}
bool assess(const Mat &raw, SharpView &v, const Mat &endpoint = {}) {
    Mat prior;
    if (!endpoint.empty())
        prior = band(light(endpoint, true), 4., 16.);
    Mat reference = band(light(raw, true), 4., 16.), candidate = band(light(v.image, true), 4., 16.);
    v.support = 0.;
    for (auto r : regions) {
        Rect sample = r;
        if (!prior.empty()) {
            // Use the shift of the original exposure hypothesis. Never optimize
            // the alignment on synthesized texture or use it in the blur replay.
            Mat matches;
            matchTemplate(prior(r + Size(16, 16) - Point(8, 8)), reference(r), matches, TM_CCOEFF_NORMED);
            Point best;
            minMaxLoc(matches, nullptr, nullptr, nullptr, &best);
            sample += best - Point(8, 8);
            if (correlation(prior(sample), candidate(sample)) < .98)
                return false;
        }
        double score = correlation(reference(r), candidate(sample));
        if (score < .75)
            return false;
        v.support += score * .25;
    }
    v.detail = contrast(band(light(v.image, true), .65, 2.2)(face));
    if (v.support < (prior.empty() ? .85 : .90) || v.detail < 1. || v.detail > 7.5)
        return false;
    Mat a, b;
    resize(light(raw), a, {64, 64}, 0, 0, INTER_AREA);
    resize(light(v.image), b, {64, 64}, 0, 0, INTER_AREA);
    Rect roi(16, 22, 32, 29);
    double best = std::numeric_limits<double>::max();
    for (double sigma : {0., .5, 1., 1.5, 2.}) {
        Mat h = heldout(a, sigma == 0. ? b : smooth(b, sigma));
        double error = norm(h(roi), a(roi), NORM_L1);
        if (error < best) {
            best = error;
            v.replay = correlation(h(roi), a(roi));
        }
    }
    return v.replay >= .90;
}

// Four independently sampled crops give intervals rather than a single
// landmark estimate. Distances are normalized to a 128-pixel eye baseline.
struct Signature {
    std::array<double, 8> low, high;
    Signature() {
        low.fill(1.e9);
        high.fill(-1.e9);
    }
    bool measure(const Mat &image, ov::InferRequest &request) {
        for (auto view : std::array<Vec3f, 4>{Vec3f(.80f, 0, 0), Vec3f(.74f, 0, 0), Vec3f(.78f, -4, 3),
                                              Vec3f(.82f, 4, -3)}) {
            FacePoints p;
            if (!sampleFacePoints(image, request, view, p)) return false;
            auto avg = [&](int start, int count) {
                Point2d result;
                for (int i = 0; i < count; ++i)
                    result += p[start + i];
                return result * (1. / count);
            };
            auto left = avg(60, 8), right = avg(68, 8);
            double length = norm(right - left), width = norm(p[82] - p[76]);
            if (length <= 80. || length >= 180. || right.x - left.x < .86 * length || width <= 45. ||
                width >= 190.)
                return false;
            for (auto c : {left, right})
                if (c.x < 80 || c.y < 80 || c.x > 420 || c.y > 420)
                    return false;
            Point2d u = (right - left) * (1. / length), v(-u.y, u.x);
            Point2d eyes = (left + right) * .5, gaze = avg(96, 2) - eyes;
            std::array<double, 8> change{.5 * (avg(65, 3) - avg(61, 3) + avg(73, 3) - avg(69, 3)).dot(v),
                                         (eyes - avg(33, 18)).dot(v),
                                         (p[59] - p[55]).dot(u),
                                         (p[82] - p[76]).dot(u),
                                         (avg(93, 3) - avg(89, 3)).dot(v),
                                         .5 * (p[90] + p[94] - p[76] - p[82]).dot(v),
                                         gaze.dot(u),
                                         gaze.dot(v)};
            for (size_t j = 0; j < change.size(); ++j) {
                double value = change[j] * 128. / length;
                low[j] = std::min(low[j], value);
                high[j] = std::max(high[j], value);
            }
        }
        return true;
    }
    // A single expression can be sufficient when the change survives
    // all crops in BOTH the exposure estimates and the rendered faces.
    bool corroborated(const Signature& other, const Signature& guide, const Signature& second,
                      const std::array<double, 4>& fine, const std::array<double, 4>& observed) const {
        constexpr std::array<double, 8> limits{3.5, 5., 6., 8., 6., 6., 4., 3.5};
        for (size_t k = 0; k < limits.size(); ++k) {
            const size_t region = k == 2 ? 2 : (k >= 3 && k <= 5 ? 3 : 0);
            if (fine[region] < .15 || observed[region] < .15 ||
                (region == 0 && (fine[1] < .15 || observed[1] < .15)))
                continue;
            auto agrees = [&](double rendered, double measured) {
                return rendered >= limits[k] && measured >= limits[k];
            };
            if (agrees(low[k] - other.high[k], guide.low[k] - second.high[k]) ||
                agrees(other.low[k] - high[k], second.low[k] - guide.high[k]))
                return true;
        }
        return false;
    }
    bool separated(const Signature &b, const std::array<double, 4> &fine) const {
        auto gap = [&](int k) { return std::max(low[k] - b.high[k], b.low[k] - high[k]); };
        int families = 0;
        if (std::min(fine[0], fine[1]) >= .15) {
            families += int(gap(0) >= 3.5 || gap(6) >= 4. || gap(7) >= 3.5);
            families += int(gap(1) >= 5.);
        }
        if (fine[2] >= .15 && gap(2) >= 6.)
            ++families;
        if (fine[3] >= .15 && (gap(3) >= 8. || gap(4) >= 6. || gap(5) >= 6.))
            ++families;
        return families >= 2;
    }
};
}

namespace {
// Retain the exposure's chroma and low frequencies. Only add the part of
// the aligned generator texture not explained by the observed fine lines.
Mat projectTexture(const Mat& view, const Mat& draft, bool supported) {
    auto pool = [](const Mat& x) {
        Mat avg;
        boxFilter(x, avg, -1, {21, 21});
        return avg;
    };
    Mat x = light(view), z = light(align(view, floats(draft)));
    Mat a = smooth(x, 1.9), b = smooth(z, 1.9);
    Mat m = a - smooth(x, 8.), n = b - smooth(z, 8.);
    Mat u = x - a, v = z - b;
    Mat mm = pool(m.mul(m)), nn = pool(n.mul(n)), uu = pool(u.mul(u));
    Mat trust = bounded(pool(m.mul(n)) / root((mm + 1.).mul(nn + 1.)), 0., 1.);
    Mat slope = bounded(pool(v.mul(u)) / (uu + .50), 0., 1.5);
    Mat residual = v - slope.mul(u);
    // Limit the local residual energy using only the exposure estimate.
    Mat room = root(.25 + .30 * uu + .013 * mm);
    Mat fine = residual.mul(cv::min(1., room / root(.25 + pool(residual.mul(residual)))));
    Mat scale = bounded(root((mm + 4.) / (nn + 4.)), .5, 1.5);
    Mat delta = (scale.mul(n) - m).mul(trust);
    Mat change = (.55 + .45 * trust).mul(fine) + .29 * delta;
    if (supported) {
        // Without a second time sample, rely on the observed fine lines
        // when their local polarity agrees with the generated high band.
        Mat coherence = bounded(pool(v.mul(u)) / root((uu + .25).mul(pool(v.mul(v)) + .25)), 0., 1.);
        Mat gain = bounded(slope - 1., 0., .45);
        Mat boost = gain.mul(trust).mul(coherence).mul(u);
        change = (.30 + .65 * coherence).mul((.55 + .45 * trust).mul(fine)) + .08 * delta + boost;
    }
    return bytes(floats(view) + rgb(bounded(change, -34., 34.)));
}
}

// Remove translations separately in each patch. Use only the guides to
// estimate shifts. The final portraits must preserve the signed change.
bool corroboratedAppearance(const Mat& a, const Mat& b, const Mat& x, const Mat& y) {
    for (const auto* p : {&a, &b, &x, &y})
        if (p->type() != CV_8UC3 || p->size() != Size(side, side))
            throw std::invalid_argument("Invalid appearance comparison.");
    const auto base = [](const Mat& p) {
        Mat z = light(p);
        return std::array<Mat, 2>{band(z, 1.6, 7.), band(z, 3., 12.)};
    };
    const auto u = base(a), v = base(b);
    const Mat s = band(light(x), 1.6, 7.), t = band(light(y), 1.6, 7.);
    auto residual = [](const Mat& p, const Mat& q) -> Mat {
        const double m = .5 + contrast(p), n = .5 + contrast(q);
        return std::min(m, n) * ((p - mean(p)[0]) / m - (q - mean(q)[0]) / n);
    };
    auto check = [&](const auto& ref, const auto& other, const Mat& left, const Mat& right,
                     Rect r, Point& shift) {
        Mat scores;
        matchTemplate(other[1](r + Size(24, 24) - Point(12, 12)), ref[1](r), scores, TM_CCOEFF_NORMED);
        minMaxLoc(scores, nullptr, nullptr, nullptr, &shift);
        shift -= Point(12, 12);
        const Rect sample = r + shift;
        const Mat p = ref[0](r), q = other[0](sample), l = left(r), h = right(sample);
        const Mat before = residual(p, q), after = residual(l, h);
        if (contrast(before) < 3. || contrast(after) < 3. || correlation(before, after) < .90)
            return 0.;
        return 1. - std::max(correlation(p, q), correlation(l, h));
    };
    std::array<double, 4> change{};
    for (size_t i = 0; i < regions.size(); ++i) {
        Point f, g;
        const double forward = check(u, v, s, t, regions[i], f);
        const double backward = check(v, u, t, s, regions[i], g);
        if (std::abs(f.x + g.x) + std::abs(f.y + g.y) <= 1)
            change[i] = std::min(forward, backward);
    }
    const double eyes = std::max(change[0], change[1]), lower = std::max(change[2], change[3]);
    return std::min(eyes, lower) >= .10 && std::max(eyes, lower) >= .18;
}

std::vector<SharpView> projectedViews(const Mat& raw, const std::vector<Mat>& views,
                                      const std::vector<Mat>& drafts, ov::InferRequest& landmarks,
                                      bool evidence) {
    // One exposure can still yield five illumination hypotheses under
    // a strong red cast. Projecting onto its dark eyes would erase detail.
    if (views.size() == 1 && drafts.size() == 5) {
        if (views.front().type() != raw.type() || views.front().size() != raw.size())
            throw std::invalid_argument("Invalid illumination guide.");
        return selectSharp(raw, drafts, landmarks);
    }
    if (raw.size() != Size(side, side) || raw.type() != CV_8UC3 ||
        !((views.size() == 1 && drafts.size() == 1) || (views.size() == 2 && (drafts.size() == 2 || drafts.size() == 5))))
        throw std::invalid_argument("Invalid projection group.");
    std::vector<SharpView> good;
    for (size_t i = 0; i < views.size(); ++i) {
        const int branch = views.size() == 1 ? 0 : int(i + 1);
        const auto& p = views[i];
        const auto& draft = drafts[drafts.size() == 2 ? i : branch];
        if (p.type() != raw.type() || p.size() != raw.size() ||
            draft.type() != raw.type() || draft.size() != raw.size())
            throw std::invalid_argument("Invalid projection input.");
        SharpView v{projectTexture(p, draft, evidence && views.size() == 1), 0., 0., 0., branch};
        if (!clippedEye(v.image) && assess(raw, v, p))
            good.push_back(v);
    }
    if (good.size() == 2) {
        // Replay alone rewards staying blurred. Among accepted views,
        // prefer supported detail, saturating the reward on sharp faces.
        auto merit = [](const SharpView& v) {
            return v.replay * v.support * std::min(v.detail, 3.);
        };
        if (merit(good[1]) > merit(good[0]))
            std::swap(good[0], good[1]);
        std::array<double, 4> fine;
        Signature a, b;
        bool apart = false;
        if (changedRegions(good[0].image, good[1].image, fine) &&
            a.measure(good[0].image, landmarks) && b.measure(good[1].image, landmarks)) {
            apart = a.separated(b, fine);
            if (evidence && !apart) {
                const auto& x = views[good[0].hypothesis - 1];
                const auto& y = views[good[1].hypothesis - 1];
                Signature u, v;
                std::array<double, 4> observed{};
                if (changedRegions(x, y, observed)) {
                    apart = corroboratedAppearance(x, y, good[0].image, good[1].image) ||
                            (u.measure(x, landmarks) && v.measure(y, landmarks) &&
                             a.corroborated(b, u, v, fine, observed));
                }
            }
        }
        if (!apart)
            good.resize(1);
    }
    return good;
}

// Fit color to the observation without warping the generated eye and lip
// contours back onto a blurred double edge. Average overlapping local fits.
Mat colorPortrait(const Mat& guide, const Mat& draft) {
    if (guide.type() != CV_8UC3 || guide.size() != Size(side, side) ||
        draft.type() != guide.type() || draft.size() != guide.size())
        throw std::invalid_argument("Expected two aligned BGR portraits.");
    Mat x = light(guide), z = light(draft);
    Mat m = smooth(x, 2.), n = smooth(z, 2.);
    constexpr double radius = 9., prior = 144.;
    Mat a = smooth(m, radius), b = smooth(n, radius);
    Mat xx = cv::max(0., smooth(m.mul(m), radius) - a.mul(a));
    Mat zz = cv::max(0., smooth(n.mul(n), radius) - b.mul(b));
    Mat xz = smooth(m.mul(n), radius) - a.mul(b);
    // In a flat patch, regularize toward the local contrast ratio.
    Mat local = bounded(root((xx + 64.) / (zz + 64.)), .45, 1.55);
    Mat gain = bounded((xz + prior * local) / (zz + prior), .38, 1.55);
    Mat y = smooth(a - b.mul(gain), radius * .6) + smooth(gain, radius * .6).mul(z);
    Mat color = smooth(floats(guide) - rgb(x), 5.);
    return bytes(rgb(y) + color);
}

std::vector<SharpView> colorViews(const Mat& raw, const std::vector<Mat>& guides,
                                  const std::vector<Mat>& drafts, ov::InferRequest& landmarks) {
    if (raw.type() != CV_8UC3 || raw.size() != Size(side, side) || guides.empty() ||
        guides.size() != drafts.size() || guides.size() > 4)
        throw std::invalid_argument("Invalid color portrait group.");
    std::vector<SharpView> good;
    std::vector<double> quality;
    for (size_t i = 0; i < guides.size(); ++i) {
        SharpView view{colorPortrait(guides[i], drafts[i]), 0., 0., 0., int(i)};
        if (clippedEye(view.image) || !assess(raw, view))
            continue;
        quality.push_back(view.replay * view.support * std::min(view.detail, 3.));
        good.push_back(view);
    }
    if (good.size() < 2)
        return good;
    std::vector<Signature> shapes(good.size());
    std::vector<unsigned> rows(good.size());
    std::vector<bool> valid(good.size());
    for (size_t i = 0; i < good.size(); ++i) {
        valid[i] = shapes[i].measure(good[i].image, landmarks);
        if (!valid[i])
            continue;
        for (size_t j = 0; j < i; ++j) {
            std::array<double, 4> fine;
            if (!valid[j] || !changedRegions(good[i].image, good[j].image, fine))
                continue;
            const auto& a = guides[good[i].hypothesis];
            const auto& b = guides[good[j].hypothesis];
            std::array<double, 4> observed{};
            Signature u, v;
            if (shapes[i].separated(shapes[j], fine) ||
                (changedRegions(a, b, observed) && u.measure(a, landmarks) && v.measure(b, landmarks) &&
                 shapes[i].corroborated(shapes[j], u, v, fine, observed))) {
                rows[i] |= 1u << j;
                rows[j] |= 1u << i;
            }
        }
    }
    std::vector<SharpView> result;
    for (int i : compatibleSet(rows, quality))
        result.push_back(good[i]);
    return result;
}

// Keep the decoder's high frequencies while fitting the spatial scales
// seen in the motion hypothesis. Apply the adjoint Gaussian to each
// residual, so unobservable fine detail is not directly overwritten.
Mat projectAppearance(const Mat& phase, const Mat& draft) {
    if (phase.type()!=CV_8UC3 || phase.size()!=Size(side,side) ||
        draft.type()!=phase.type() || draft.size()!=phase.size())
        throw std::invalid_argument("Invalid portrait projection.");
    const Mat guide=light(align(phase,draft)), observed=light(phase);
    const Mat src=band(guide,2.,13.), dst=band(observed,2.,13.);
    const double gain=std::clamp(src(face).dot(dst(face))/(src(face).dot(src(face))+face.area()),.68,1.42);
    Mat prior=smooth(observed,12.)+gain*(guide-smooth(guide,12.));
    Mat fit=prior.clone();
    // Match the phase at a common scale. The small tether bounds the
    // inverse filter in poorly observed regions.
    for (double sigma : {4.2,2.4}) {
        const Mat target=smooth(observed,sigma);
        for (int i=0;i<3;++i) {
            const Mat residual=target-smooth(fit,sigma);
            fit+=smooth(residual,sigma)+.09*(prior-fit);
        }
    }
    return bytes(floats(phase)+rgb(bounded(fit-observed,-72.,72.)));
}

// Transfer fine facial detail at the pose predicted for this exposure.
// The motion image owns the shape. Bound the new texture by existing
// local contrast and remove the DC component after applying the gain.
Mat phaseTexture(const Mat& phase, const Mat& draft) {
    if (phase.size()!=Size(side,side) || phase.type()!=CV_8UC3 ||
        draft.size()!=phase.size() || draft.type()!=phase.type())
        throw std::invalid_argument("Expected two aligned portrait images.");
    const Mat x=light(phase), z=light(align(phase,draft));
    auto rms=[](const Mat& p) {
        Mat power;
        boxFilter(p.mul(p),power,-1,Size(23,23));
        return root(power+.01);
    };
    const Mat support=rms(band(x,1.3,5.));
    const Mat observed=rms(band(x,.65,2.2));
    const Mat proposed=rms(band(z,.65,2.2));
    // A strong, already sharp contour should not get a second outline.
    const Mat budget=bounded((.42*support+.85-.58*observed)/(proposed+.35),.12,.95);
    const Mat strength=bounded((support-.25)/1.8,0.,1.);
    const Mat residual=(z-smooth(z,1.35))+.46*band(z,1.35,3.1);
    const Mat delta=smooth(budget.mul(strength),2.).mul(residual);
    return bytes(floats(phase)+rgb(bounded(delta-smooth(delta,3.1),-34.,34.)));
}

// Keep the phase's broad contours. At finer scales, separate detail that
// follows those contours from new texture orthogonal to them. A confident
// edge should not acquire a second outline from a misregistered draft.
Mat fusePhaseDetail(const Mat& phase, const Mat& draft) {
    if (phase.type()!=CV_8UC3 || phase.size()!=Size(side,side) ||
        draft.type()!=phase.type() || draft.size()!=phase.size())
        throw std::invalid_argument("Expected a 512px phase and portrait draft.");
    const Mat x=light(phase), z=light(align(phase,draft));
    Mat delta=Mat::zeros(x.size(),CV_32F);
    Mat a=x,b=z;
    for (double sigma : {1.15, 2.8, 6.}) {
        Mat low=smooth(x,sigma), guide=smooth(z,sigma);
        const Mat u=a-low, v=b-guide;
        const auto pool=[sigma](const Mat& y) {
            const int r=cvRound(3.*sigma+5.);
            Mat m;
            boxFilter(y,m,-1,Size(2*r+1,2*r+1));
            return m;
        };
        const Mat power=pool(u.mul(u)), target=pool(v.mul(v));
        const Mat cross=pool(u.mul(v));
        const Mat energy=power+1.;
        const Mat agreement=bounded(cross/root(energy.mul(target+1.)),0.,1.);
        const Mat projection=bounded(cross/energy,-1.5,2.0);
        const Mat innovation=v-projection.mul(u);
        // Unobserved fine detail is a hypothesis. Allow it more latitude
        // than a disagreement in the middle band that carries eye shape.
        const double freedom=sigma<2. ? .87 : sigma<4. ? .51 : .19;
        const Mat cap=bounded(root((power+6.)/(target+1.)),.38,1.);
        const Mat weight=freedom*(.56+.44*agreement).mul(cap);
        const Mat reinforcement=bounded(projection-1.,0.,.50);
        delta+=weight.mul(innovation)+agreement.mul(reinforcement).mul(u);
        a=low;
        b=guide;
    }
    return bytes(floats(phase)+rgb(bounded(delta,-48.,48.)));
}

// Transfer only motion-conditioned high bands. Reproject the proposed texture
// relative to the corresponding exposure, not the opposite end or the average.
std::vector<SharpView> exposureDetail(const Mat &raw, const std::vector<Mat> &views,
                                      const std::vector<Mat> &drafts) {
    if (raw.size() != Size(512, 512) || raw.type() != CV_8UC3 || views.empty() || views.size() > 2 ||
        (drafts.size() != 5 && !(drafts.size() == 1 && views.size() == 1)))
        throw std::invalid_argument("Invalid exposure-detail group.");
    auto pool = [](const Mat &p) -> Mat {
        Mat x;
        boxFilter(p, x, -1, {19, 19});
        return x;
    };
    std::vector<SharpView> result;
    for (size_t i = 0; i < views.size(); ++i) {
        const size_t branch = views.size() == 1 ? 0 : i + 3;
        if (views[i].size() != raw.size() || views[i].type() != raw.type() ||
            drafts[branch].size() != raw.size() || drafts[branch].type() != raw.type())
            throw std::invalid_argument("Invalid exposure-detail view.");
        Mat y = light(views[i]), z = light(align(views[i], drafts[branch]));
        Mat a = band(y, 1.6, 6.), b = band(z, 1.6, 6.);
        Mat trust = bounded(pool(a.mul(b)) / root((pool(a.mul(a)) + .4).mul(pool(b.mul(b)) + .4)), 0., 1.);
        Mat u = y - smooth(y, 2.25), v = z - smooth(z, 2.25);
        Mat gain = cv::min(1., 1.35 * root((pool(u.mul(u)) + 1.) / (pool(v.mul(v)) + 1.)));
        Mat change = (.65 + .2 * trust).mul(trust.mul(gain).mul(v) - .4 * u);
        Mat src = floats(views[i]), adjusted = bytes(src + rgb(change));
        // Quantize before mixing so saturated channels affect the measured residual.
        Mat delta = light(adjusted) - y;
        SharpView candidate{bytes(src + rgb(.5 * delta)), 0., 0., 0., int(branch)};
        if (assess(raw, candidate, views.size() == 2 ? views[i] : Mat{}))
            result.push_back(candidate);
    }
    if (result.size() == 2) {
        std::array<double, 4> fine;
        if (!changedRegions(result[0].image, result[1].image, fine)) {
            if (result[1].replay * result[1].support > result[0].replay * result[0].support)
                result[0] = result[1];
            result.resize(1);
        }
    }
    return result;
}

// A dark bar can survive blur replay and be common to every draft. Check the
// final tonal range, excluding small pupils, thin lashes and unlit regions.
bool clippedEye(const Mat &image) {
    if (image.type() != CV_8UC3 || image.size() != Size(side, side))
        throw std::invalid_argument("Expected an aligned 512x512 BGR portrait.");
    for (int i = 0; i < 2; ++i) {
        Mat eye = light(image(regions[i]), true);
        if (mean(eye)[0] < 45.)
            continue;
        Mat center = eye(Rect(12, 13, 84, 39)), labels, stats, centroids;
        int count = connectedComponentsWithStats(center <= 3., labels, stats, centroids);
        for (int j = 1; j < count; ++j)
            if (stats.at<int>(j, CC_STAT_WIDTH) * 3 >= center.cols &&
                stats.at<int>(j, CC_STAT_HEIGHT) >= 5 &&
                stats.at<int>(j, CC_STAT_AREA) * 25 >= center.size().area())
                return true;
    }
    return false;
}

namespace {
void collectSharp(const Mat& raw, const std::vector<Mat>& drafts, ov::InferRequest& landmarks, int offset,
                  std::vector<SharpView>& good, std::vector<Signature>& shapes) {
    if (raw.type() != CV_8UC3 || raw.size() != Size(side, side) || (drafts.size() != 1 && drafts.size() != 5))
        throw std::invalid_argument("Unexpected sharp-view set.");
    for (const auto &p : drafts)
        if (p.type() != raw.type() || p.size() != raw.size())
            throw std::invalid_argument("Invalid sharp-view image.");
    Scene scene(raw);
    auto levels = energies(drafts, 25);
    auto typical = medianField(levels);
    std::vector<Mat> originals, controls, texture, finished;
    std::vector<Tone> tones;
    for (size_t i = 0; i < drafts.size(); ++i) {
        auto &pic = drafts[i];
        originals.push_back(scene.control(pic));
        Mat fraction = smooth(bounded(1. - 1.35 * typical / levels[i], 0., .85), 3.);
        Mat y = light(pic), residual = y - smooth(y, 4.);
        Mat limited = bytes(floats(pic) - rgb(fraction.mul(residual)));
        controls.push_back(scene.control(limited));
        tones.push_back(scene.estimate(limited));
        texture.push_back(tones.back().energy);
    }
    Mat typicalTexture = medianField(texture);
    for (auto &tone : tones)
        finished.push_back(tone.render(typicalTexture));
    auto before = energies(originals, 21), check = energies(controls, 21), after = energies(finished, 21);
    auto a = medianField(before), b = medianField(check), c = medianField(after);
    Rect portrait(95, 116, 323, 326);
    for (size_t i = 0; i < drafts.size(); ++i) {
        // A duplicate lip or broken frame can occupy much less than 1% of the
        // whole portrait. Inspect each region before attenuating the texture.
        bool artifact = false;
        for (Rect r : regions)
            artifact |= excessive(before[i], a, r);
        if (artifact || excessive(check[i], b, portrait) || excessive(after[i], c, portrait) ||
            clippedEye(finished[i]))
            continue;
        SharpView view{finished[i], 0., 0., 0., offset + int(i)};
        Signature shape;
        if (assess(raw, view) && shape.measure(view.image, landmarks)) {
            good.push_back(view);
            shapes.push_back(shape);
        }
    }
}
}

// Each bit in row i marks a view compatible with i. Exhaustive search is
// bounded by three guides times at most five generator branches each.
std::vector<int> compatibleSet(const std::vector<unsigned>& rows, const std::vector<double>& quality,
                               unsigned preferredSingles) {
    if (rows.size() > 15 || rows.size() != quality.size())
        throw std::invalid_argument("Invalid candidate graph.");
    const unsigned end = 1u << rows.size();
    if (preferredSingles >= end)
        throw std::invalid_argument("Unknown single candidate.");
    for (size_t i = 0; i < rows.size(); ++i) {
        if (!std::isfinite(quality[i]) || rows[i] >= end || (rows[i] & (1u << i)))
            throw std::invalid_argument("Invalid candidate graph row.");
        for (size_t j = 0; j < i; ++j)
            if (((rows[i] >> j) & 1u) != ((rows[j] >> i) & 1u))
                throw std::invalid_argument("Asymmetric candidate relation.");
    }
    unsigned winner = 0;
    std::tuple<int, bool, double, double> best{};
    for (unsigned mask = 1; mask < end; ++mask) {
        const int count = std::popcount(mask);
        if (count < std::get<0>(best))
            continue;
        double weakest = std::numeric_limits<double>::infinity(), total = 0.;
        unsigned left = mask;
        bool valid = true;
        while (left) {
            const int i = std::countr_zero(left);
            left &= left - 1;
            if (left & ~rows[i]) {
                valid = false;
                break;
            }
            weakest = std::min(weakest, quality[i]);
            total += quality[i];
        }
        auto score = std::make_tuple(count, count == 1 && (mask & preferredSingles), weakest, total);
        if (valid && score > best) {
            best = score;
            winner = mask;
        }
    }
    std::vector<int> chosen;
    for (; winner; winner &= winner - 1)
        chosen.push_back(std::countr_zero(winner));
    std::stable_sort(chosen.begin(), chosen.end(), [&](int a, int b) { return quality[a] > quality[b]; });
    return chosen;
}

std::vector<SharpView> sharpCover(const Mat& raw, const std::vector<std::vector<Mat>>& families,
                                  ov::InferRequest& landmarks) {
    if (families.empty() || families.size() > 3)
        throw std::invalid_argument("Expected one to three guide sets.");
    std::vector<SharpView> good;
    std::vector<Signature> shapes;
    for (size_t k = 0; k < families.size(); ++k)
        collectSharp(raw, families[k], landmarks, int(5*k), good, shapes);
    std::vector<unsigned> rows(good.size());
    unsigned central = 0, direct = 0;
    std::vector<double> quality;
    for (size_t i = 0; i < good.size(); ++i) {
        // A latent excursion can change glasses or hair despite excellent
        // blur replay. Reserve it for diversity if a direct view survived.
        if (good[i].hypothesis % 5 == 0)
            central |= 1u << i;
        if (good[i].hypothesis % 5 <= 2)
            direct |= 1u << i;
        quality.push_back(good[i].support * good[i].replay);
        for (size_t j = 0; j < i; ++j) {
            std::array<double, 4> fine;
            if (changedRegions(good[i].image, good[j].image, fine) && shapes[i].separated(shapes[j], fine)) {
                rows[i] |= 1u << j;
                rows[j] |= 1u << i;
            }
        }
    }
    std::vector<SharpView> result;
    for (int i : compatibleSet(rows, quality, central ? central : direct))
        result.push_back(good[i]);
    return result;
}

std::vector<SharpView> selectSharp(const Mat &raw, const std::vector<Mat> &drafts,
                                   ov::InferRequest &landmarks) {
    std::vector<SharpView> good;
    std::vector<Signature> shapes;
    collectSharp(raw, drafts, landmarks, 0, good, shapes);
    if (good.empty())
        return {};
    auto rank = [&](size_t i) { return good[i].support * good[i].replay; };
    size_t single = 0;
    std::vector<SharpView> pair;
    double best = 0.;
    for (size_t i = 0; i < good.size(); ++i) {
        if (good[0].hypothesis != 0 && rank(i) > rank(single))
            single = i;
        for (size_t j = i + 1; j < good.size(); ++j) {
            std::array<double, 4> fine;
            if (!changedRegions(good[i].image, good[j].image, fine) || !shapes[i].separated(shapes[j], fine))
                continue;
            double score = std::min(rank(i), rank(j));
            if (score > best) {
                best = score;
                pair = {good[i], good[j]};
                if (rank(i) < rank(j))
                    std::swap(pair[0], pair[1]);
            }
        }
    }
    if (pair.empty())
        return {good[single]};
    return pair;
}
}
