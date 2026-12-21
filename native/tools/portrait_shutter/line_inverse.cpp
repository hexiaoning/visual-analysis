#include "line_inverse.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <stdexcept>

namespace portrait_shutter {
namespace {
using std::vector;
using Pixel = cv::Vec3b;
struct Edge { int target, weight; };
using Graph = vector<vector<Edge>>;

void check(const cv::Mat& x, Motion m) {
    if (x.empty() || x.type() != CV_8UC3 || x.rows > 2048 || x.cols > 2048 ||
        m.length < 3 || m.length > 41 || m.length % 2 == 0 ||
        !((m.dx == 0 && m.dy == 1) || (m.dx == 1 && m.dy >= -1 && m.dy <= 1)))
        throw std::invalid_argument("Expected BGR8, supported direction and odd length 3..41");
}

struct Ray {
    cv::Point start, step;
    int size;
    cv::Point at(int i) const { return start + i*step; }
};

vector<Ray> rays(cv::Size size, Motion m) {
    vector<Ray> lines;
    auto add = [&](int x, int y) {
        const int nx = m.dx ? size.width-x : size.height;
        const int ny = m.dy == 1 ? size.height-y : m.dy == -1 ? y+1 : size.width;
        lines.push_back({{x,y}, {m.dx,m.dy}, std::min(nx, ny)});
    };
    if (m.dx) for (int y = 0; y < size.height; ++y) add(0, y);
    if (m.dy) for (int x = m.dx; x < size.width; ++x) add(x, m.dy == 1 ? 0 : size.height-1);
    return lines;
}

// Shortest paths with implicit edges from a super-source set to the requested
// prefix values. A strict improvement using >= |V| arcs contains a negative cycle.
bool closeDown(const Graph& g, vector<int>& x) {
    const int n = static_cast<int>(g.size());
    std::deque<int> q;
    vector<char> active(n, 1);
    vector<int> depth(n);
    for (int i = 0; i < n; ++i) q.push_back(i);
    while (!q.empty()) {
        const int u = q.front();
        q.pop_front();
        active[u] = 0;
        for (const auto [v,w] : g[u]) {
            const int cost = x[u]+w;
            if (x[v] <= cost) continue;
            x[v] = cost;
            depth[v] = depth[u]+1;
            if (depth[v] >= n) return false;
            if (!active[v]) {
                if (!q.empty() && x[q.front()] > cost) q.push_front(v);
                else q.push_back(v);
                active[v] = 1;
            }
        }
    }
    return true;
}

bool fitRay(const Ray& ray, int h, const cv::Mat& obs, const cv::Mat& prior, cv::Mat& result) {
    const int n = ray.size;
    Graph g(n+1), reverse(n+1);
    vector<int> lower(n+1), negUpper(n+1);
    auto edge = [&](int u, int v, int w) {
        g[u].push_back({v,w});
        reverse[v].push_back({u,w});
    };
    for (int ch = 0; ch < 3; ++ch) {
        double acc = 0.;
        for (int i = 0; i <= n; ++i) {
            g[i].clear();
            reverse[i].clear();
        }
        lower[0] = negUpper[0] = 0;
        for (int i = 0; i < n; ++i) {
            const int l = std::max(i-h, 0), r = std::min(i+h+1, n);
            const int length = r-l;
            const cv::Point pos = ray.at(i);
            const int low = length*obs.at<Pixel>(pos)[ch] - length/2;
            // S[r]-S[l] is the sum before half-up rounding.
            edge(l, r, low+length-1);
            edge(r, l, -low);
            edge(i, i+1, 255);
            edge(i+1, i, 0);
            acc += std::clamp(prior.at<cv::Vec3f>(pos)[ch], 0.f, 255.f);
            lower[i+1] = static_cast<int>(std::round(acc));
            negUpper[i+1] = -lower[i+1];
        }
        if (!closeDown(g, lower) || !closeDown(reverse, negUpper)) return false;
        // Feasible real midpoints stay feasible under simultaneous floor:
        // floor(a) <= floor(b+w) = floor(b)+w for each integer bound w.
        for (int i = 0; i <= n; ++i) lower[i] = (lower[i]-negUpper[i]) >> 1;
        for (int i = 0; i < n; ++i) {
            const int z = lower[i+1]-lower[i];
            if (z < 0 || z > 255) throw std::logic_error("Projection outside channel range");
            result.at<Pixel>(ray.at(i))[ch] = static_cast<uchar>(z);
        }
    }
    return true;
}

// Symmetric band matrix. Factor once per perpendicular frequency band.
struct System {
    int n, width;
    vector<double> data;
    double& a(int i, int j) { return data[i*width+i-j]; }
    System(int size, int h, double frequency, double strength)
        : n(size), width(2*h+1), data(n*width) {
        for (int i = 0; i < n; ++i) {
            const int l = std::max(i-h, 0), r = std::min(i+h+1, n);
            const double w = 1./((r-l)*(r-l));
            for (int j = l; j < r; ++j)
                for (int k = l; k <= j; ++k) a(j,k) += w;
        }
        // K'K + strength*(.065*T + .057*T'T), T the first-difference
        // Laplacian plus the perpendicular frequency eigenvalue.
        for (int i = 0; i < n; ++i) {
            const double center = (i>0)+(i+1<n)+frequency;
            a(i,i) += strength*.065*center;
            if (i) a(i,i-1) -= strength*.065;
            for (int j = std::max(0, i-1); j <= std::min(n-1, i+1); ++j)
                for (int k = std::max(0, i-1); k <= j; ++k)
                    a(j,k) += strength*.057*(j == i ? center : -1.)*(k == i ? center : -1.);
        }
        for (int i = 0; i < n; ++i) {
            const int first = std::max(0, i-width+1);
            for (int j = first; j <= i; ++j) {
                double s = a(i,j);
                for (int k = first; k < j; ++k) s -= a(i,k)*a(j,k);
                if (i == j && !(s > 0.)) throw std::logic_error("Singular shutter system");
                a(i,j) = i == j ? std::sqrt(s) : s/a(j,j);
            }
        }
    }
    void solve(vector<cv::Vec3d>& rhs) {
        for (int i = 0; i < n; ++i) {
            for (int j = std::max(0,i-width+1); j < i; ++j) rhs[i] -= rhs[j]*a(i,j);
            rhs[i] /= a(i,i);
        }
        for (int i = n-1; i >= 0; --i) {
            for (int j = i+1; j < std::min(n,i+width); ++j) rhs[i] -= rhs[j]*a(j,i);
            rhs[i] /= a(i,i);
        }
    }
};

void solveLine(const Ray& line, int h, System& system, cv::Mat& frame) {
    vector<cv::Vec3d> rhs(line.size, cv::Vec3d::all(0.));
    for (int i = 0; i < line.size; ++i) {
        const int l = std::max(i-h,0), r = std::min(i+h+1,line.size);
        const auto v = cv::Vec3d(frame.at<cv::Vec3f>(line.at(i)))/(r-l);
        for (int j = l; j < r; ++j) rhs[j] += v;
    }
    system.solve(rhs);
    for (int i = 0; i < line.size; ++i)
        frame.at<cv::Vec3f>(line.at(i)) = cv::Vec3f(rhs[i]);
}

void transform(cv::Mat& frame, bool inverse) {
    cv::Mat plane;
    cv::transpose(frame.reshape(1), plane);
    cv::dct(plane, plane, cv::DCT_ROWS | (inverse ? cv::DCT_INVERSE : 0));
    cv::Mat dest = frame.reshape(1);
    cv::transpose(plane, dest);
}

cv::Mat guide(const cv::Mat& observed, Motion motion, bool refine) {
    const double regularization=refine ? (motion.dx && motion.dy ? .00075 : .00035) : (motion.dx && motion.dy ? .003 : .001);
    const int h = motion.length/2;
    cv::Mat x;
    observed.convertTo(x, CV_32F);
    if (motion.dx && motion.dy) {
        const auto lines = rays(x.size(), motion);
        cv::parallel_for_(cv::Range(0, static_cast<int>(lines.size())), [&](cv::Range range) {
            for (int j = range.start; j < range.end; ++j) {
                System system(lines[j].size, h, 0., regularization);
                solveLine(lines[j], h, system, x);
            }
        });
        return x;
    }
    if (!motion.dx) cv::transpose(x,x);
    transform(x, false);
    constexpr int bands = 12;
    cv::parallel_for_(cv::Range(0,bands), [&](cv::Range range) {
        for (int b = range.start; b < range.end; ++b) {
            const int begin = b*x.rows/bands, end = (b+1)*x.rows/bands;
            double freq = 0.;
            for (int j = begin; j < end; ++j)
                freq += 2.-2.*std::cos(CV_PI*j/x.rows);
            System system(x.cols, h, freq/(end-begin), regularization);
            for (int j = begin; j < end; ++j)
                solveLine({{0,j},{1,0},x.cols}, h, system, x);
        }
    });
    transform(x, true);
    if (!motion.dx) cv::transpose(x,x);
    return x;
}
}  // namespace

cv::Mat capture(const cv::Mat& sharp, Motion motion) {
    check(sharp, motion);
    cv::Mat result(sharp.size(), CV_8UC3);
    const int h = motion.length/2;
    for (const auto& ray : rays(sharp.size(), motion)) {
        vector<cv::Vec3i> sum(ray.size+1, cv::Vec3i::all(0));
        for (int i = 0; i < ray.size; ++i)
            sum[i+1] = sum[i]+cv::Vec3i(sharp.at<Pixel>(ray.at(i)));
        for (int i = 0; i < ray.size; ++i) {
            const int l = std::max(i-h,0), r = std::min(i+h+1,ray.size);
            const auto v = sum[r]-sum[l];
            auto& out = result.at<Pixel>(ray.at(i));
            for (int c = 0; c < 3; ++c) out[c] = static_cast<uchar>((v[c]+(r-l)/2)/(r-l));
        }
    }
    return result;
}

cv::Mat project(const cv::Mat& observed, const cv::Mat& guideImage, Motion motion) {
    check(observed,motion);
    if (guideImage.size() != observed.size() || guideImage.type() != CV_32FC3 || !cv::checkRange(guideImage))
        throw std::invalid_argument("Expected a finite BGR float guide matching the observation");
    cv::Mat result(observed.size(), CV_8UC3);
    const auto lines = rays(observed.size(), motion);
    std::atomic<bool> ok{true};
    cv::parallel_for_(cv::Range(0, static_cast<int>(lines.size())), [&](cv::Range range) {
        for (int j = range.start; j < range.end && ok.load(); ++j)
            if (!fitRay(lines[j], motion.length/2, observed, guideImage, result)) ok.store(false);
    });
    if (!ok.load()) return {};
    if (cv::norm(capture(result,motion),observed,cv::NORM_INF) != 0.)
        throw std::logic_error("Inexact projection");
    return result;
}

namespace {
void checkRegion(const cv::Mat& observed, const Candidate& seed, cv::Rect region) {
    check(observed, seed.motion);
    if (region.x < 0 || region.y < 0 || region.width <= 0 || region.height <= 0 ||
        region.width > observed.cols-region.x || region.height > observed.rows-region.y)
        throw std::invalid_argument("Expected a nonempty region inside the observation");
    if (seed.image.size() != observed.size() ||
        cv::norm(capture(seed.image,seed.motion),observed,cv::NORM_INF) != 0.)
        throw std::invalid_argument("The seed must reproduce the observation exactly");
}

// A segment of a ray has two boundary prefix sums. All edge costs below
// measure unused slack relative to the seed, so no cost can be negative.
struct Segment {
    Ray ray;
    int left, right;
    cv::Vec3i loss{}, gain{};
};

vector<int> distances(const Graph& graph, int source) {
    // A path following pixel edges costs at most 2048 * 255.
    vector<int> result(graph.size(), 1<<20);
    result[source] = 0;
    if (!closeDown(graph,result)) throw std::logic_error("Negative slack cycle");
    return result;
}

void limits(const Segment& part, int ch, const cv::Mat& observed, const Candidate& seed,
            Graph& g, Graph& reverse, Support support) {
    const Ray& line=part.ray;
    const int n=line.size, h=seed.motion.length/2;
    vector<int> prefix(n+1);
    for (int i=0; i<n; ++i)
        prefix[i+1]=prefix[i]+seed.image.at<Pixel>(line.at(i))[ch];
    auto edge=[&](int u,int v,int bound) {
        int slack=bound-(prefix[v]-prefix[u]);
        if (slack<0) throw std::logic_error("Seed exceeds an exposure bound");
        g[u].push_back({v,slack});
        reverse[v].push_back({u,slack});
    };
    for (int i=0; i<n; ++i) {
        int l=std::max(0,i-h), r=std::min(n,i+h+1);
        int low=(r-l)*observed.at<Pixel>(line.at(i))[ch]-(r-l)/2;
        edge(l,r,low+r-l-1);
        edge(r,l,-low);
        int lowPixel=0,highPixel=255;
        if (support==Support::Local) {
            int distance=std::max({0,part.left-i,i+1-part.right});
            int delta=std::max(0,24-2*distance);
            int center=prefix[i+1]-prefix[i];
            lowPixel=std::max(lowPixel,center-delta);
            highPixel=std::min(highPixel,center+delta);
        }
        edge(i,i+1,highPixel);
        edge(i+1,i,-lowPixel);
    }
}

// Increase the difference z[end]-z[start] of prefix corrections by amount.
// Its upper limit is d(start,end). The closest-to-zero feasible correction
// for fixed endpoint offsets is the clamp between the two distance cones.
void adjust(const Segment& part, int ch, const Candidate& seed, cv::Mat& result,
            const vector<int>& fromStart, const vector<int>& toEnd, int amount) {
    int below=amount/2, above=amount-below;
    auto offset=[&](int i) {
        return std::clamp(0,above-toEnd[i],fromStart[i]-below);
    };
    for (int i=0; i<part.ray.size; ++i) {
        const auto pos=part.ray.at(i);
        int value=seed.image.at<Pixel>(pos)[ch]+offset(i+1)-offset(i);
        if (value<0 || value>255) throw std::logic_error("Invalid witness pixel");
        result.at<Pixel>(pos)[ch]=static_cast<uchar>(value);
    }
}

cv::Vec3i sumIn(const cv::Mat& image, cv::Rect region) {
    const auto s=cv::sum(image(region));
    return {static_cast<int>(s[0]),static_cast<int>(s[1]),static_cast<int>(s[2])};
}

void verify(const cv::Mat& observed, const cv::Mat& witness, Motion m,
            cv::Rect region, cv::Vec3i target) {
    if (sumIn(witness,region)!=target || cv::norm(capture(witness,m),observed,cv::NORM_INF)!=0.)
        throw std::logic_error("Witness does not attain its target or reproduce the observation");
}

vector<Segment> measure(const cv::Mat& observed, const Candidate& seed, cv::Rect region,
                        RegionRange& out, Support support) {
    checkRegion(observed,seed,region);
    out.minimum=out.maximum=sumIn(seed.image,region);
    vector<Segment> segments;
    for (auto line:rays(observed.size(),seed.motion)) {
        int l=0;
        while (l<line.size && !region.contains(line.at(l))) ++l;
        if (l==line.size) continue;
        int r=l+1;
        while (r<line.size && region.contains(line.at(r))) ++r;
        Segment part{line,l,r};
        for (int ch=0; ch<3; ++ch) {
            Graph g(line.size+1), reverse(line.size+1);
            limits(part,ch,observed,seed,g,reverse,support);
            auto fromLeft=distances(g,l), fromRight=distances(g,r);
            part.gain[ch]=fromLeft[r];
            part.loss[ch]=fromRight[l];
            if (!out.darkest.empty()) {
                adjust(part,ch,seed,out.darkest,fromRight,distances(reverse,l),part.loss[ch]);
                adjust(part,ch,seed,out.brightest,fromLeft,distances(reverse,r),part.gain[ch]);
            }
        }
        out.minimum-=part.loss;
        out.maximum+=part.gain;
        segments.push_back(part);
    }
    return segments;
}
} // namespace

RegionRange regionRange(const cv::Mat& observed, const Candidate& seed, cv::Rect region, Support support) {
    RegionRange result;
    result.darkest=seed.image.clone();
    result.brightest=seed.image.clone();
    measure(observed,seed,region,result,support);
    verify(observed,result.darkest,seed.motion,region,result.minimum);
    verify(observed,result.brightest,seed.motion,region,result.maximum);
    return result;
}

cv::Mat realizeSum(const cv::Mat& observed, const Candidate& seed, cv::Rect region,
                   cv::Vec3i target, Support support) {
    RegionRange bounds;
    auto segments=measure(observed,seed,region,bounds,support);
    const auto current=sumIn(seed.image,region);
    cv::Mat result=seed.image.clone();
    for (int ch=0; ch<3; ++ch) {
        if (target[ch]<bounds.minimum[ch] || target[ch]>bounds.maximum[ch])
            throw std::invalid_argument("Requested regional sum is not attainable");
        if (target[ch]==current[ch]) continue;
        bool up=target[ch]>current[ch];
        int total=up ? bounds.maximum[ch]-current[ch] : current[ch]-bounds.minimum[ch];
        int need=std::abs(target[ch]-current[ch]);
        // Split integer demand proportionally. Differencing cumulative
        // floors uses exactly 'need' and never exceeds any ray's capacity.
        int capacity=0, assigned=0;
        for (const auto& part:segments) {
            capacity+=up ? part.gain[ch] : part.loss[ch];
            int next=static_cast<int>(static_cast<long long>(capacity)*need/total);
            if (next==assigned) continue;
            Graph g(part.ray.size+1), reverse(part.ray.size+1);
            limits(part,ch,observed,seed,g,reverse,support);
            adjust(part,ch,seed,result,distances(g,up?part.left:part.right),
                   distances(reverse,up?part.right:part.left),next-assigned);
            assigned=next;
        }
    }
    verify(observed,result,seed.motion,region,target);
    return result;
}

std::vector<cv::Rect> featureRegions(Motion m) {
    // Approximate centers for a 512px aligned face. A narrow strip along
    // the motion leaves room to measure uncertainty within one exposure.
    const int w=m.dx ? 7 : 33, h=m.dy ? 7 : 17;
    std::vector<cv::Rect> regions;
    for (cv::Point p : {cv::Point{193,240}, {319,240}, {256,375}})
        regions.emplace_back(p.x-w/2,p.y-h/2,w,h);
    return regions;
}

cv::Mat featureWitness(const cv::Mat& observed, const Candidate& seed,
                       const std::array<cv::Vec3i,3>& totals) {
    if (observed.size()!=cv::Size(512,512))
        throw std::invalid_argument("Expected an aligned 512px observation");
    auto boxes=featureRegions(seed.motion);
    // With length <=41 and padding of 11 samples, the outside reach
    // of one altered segment in the observed frame is at most 31 steps.
    // The three boxes have disjoint expanded footprints for all four
    // directions. Solve them relative to the same unmodified seed.
    cv::Mat result=seed.image.clone();
    for (int i=0; i<3; ++i) {
        auto part=realizeSum(observed,seed,boxes[i],totals[i],Support::Local);
        cv::Mat delta, mask;
        cv::absdiff(part,seed.image,delta);
        cv::inRange(delta,cv::Scalar::all(0),cv::Scalar::all(0),mask);
        part.copyTo(result,mask==0);
    }
    for (int i=0; i<3; ++i)
        if (sumIn(result,boxes[i])!=totals[i]) throw std::logic_error("Joint sum mismatch");
    if (cv::norm(capture(result,seed.motion),observed,cv::NORM_INF)!=0.)
        throw std::logic_error("Joint witness replay mismatch");
    return result;
}

std::vector<Motion> estimate(const cv::Mat& observed) {
    check(observed, {1,0,3,0.});
    if (observed.size() != cv::Size(512,512))
        throw std::invalid_argument("Expected one aligned 512px BGR8 observation");
    cv::Mat x;
    observed.convertTo(x, CV_32F);
    vector<Motion> options;
    for (const cv::Point d : {cv::Point{1,0}, {0,1}, {1,1}, {1,-1}}) {
        cv::Mat filter = cv::Mat::zeros(9,9,CV_32F);
        for (int j = -3; j <= 3; ++j) {
            const auto origin = cv::Point(4,4) + cv::Point(-d.y,d.x)*j;
            const float weight = std::exp(-.32f*j*j);
            filter.at<float>(origin+d) += weight;
            filter.at<float>(origin-d) += weight;
            filter.at<float>(origin) -= 2*weight;
        }
        cv::Mat detail;
        cv::filter2D(x, detail, -1, filter);
        const cv::Rect center(64,64,384,384);
        const auto base = detail(center);
        const double energy = base.dot(base);
        if (energy < 1.) continue;
        double corr[44]{};
        for (int j = 1; j <= 43; ++j)
            corr[j] = base.dot(detail(center+d*j))/energy;
        // The two ends of a uniform path give a negative peak in the
        // autocorrelation of its second differences at the shutter length.
        for (int k = 3; k <= 41; k += 2) {
            const double score = .25*(corr[k-2]+corr[k+2])-corr[k];
            if (score >= (k == 3 ? .42 : .038) && corr[k] < corr[k-1] && corr[k] < corr[k+1])
                options.push_back({d.x,d.y,k,score});
        }
    }
    std::stable_sort(options.begin(),options.end(),
                     [](Motion a, Motion b){ return a.score > b.score; });
    return options;
}

std::vector<Candidate> restore(const cv::Mat& observed, bool refineLongMotion) {
    vector<Candidate> candidates;
    for (const auto motion : estimate(observed)) {
        // A smooth enlargement can also have a feasible inverse. Require some
        // transverse texture to survive before interpreting the peak as motion.
        const cv::Point across(-motion.dy, motion.dx);
        const cv::Rect core(1,1,observed.cols-2,observed.rows-2);
        cv::Mat center;
        observed(core).convertTo(center, CV_16S, 2.);
        cv::Mat neighbours;
        cv::add(observed(core+across), observed(core-across), neighbours, cv::noArray(), CV_16S);
        if (cv::norm(center, neighbours, cv::NORM_L1) < .75*3*core.area()) continue;
        // Reject an impossible camera before solving its complete guide.
        auto lines = rays(observed.size(), motion);
        cv::Mat warm, test(observed.size(), CV_8UC3);
        observed.convertTo(warm,CV_32F);
        bool possible = true;
        for (int j = 1; j < 8; ++j) {
            if (!fitRay(lines[j*lines.size()/8], motion.length/2, observed, warm, test)) {
                possible = false;
                break;
            }
        }
        if (!possible) continue;
        const bool refine=refineLongMotion && motion.length>=31;
        auto out = project(observed, guide(observed,motion,refine), motion);
        // Remove ringing in the guide only. A filtered image is never
        // accepted until its exposure agrees with every observed code.
        if (refine && !out.empty()) {
            cv::Mat prior, filtered;
            out.convertTo(prior,CV_32F);
            cv::bilateralFilter(prior,filtered,7,14.,1.35);
            out=project(observed,filtered,motion);
            if (out.empty()) throw std::logic_error("Lost feasible shutter solution");
        }
        if (out.empty() || cv::norm(out,observed,cv::NORM_INF) == 0.) continue;
        candidates.push_back({motion,out});
    }
    return candidates;
}
}  // namespace portrait_shutter
