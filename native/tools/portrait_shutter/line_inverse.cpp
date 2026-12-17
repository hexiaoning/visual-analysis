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

cv::Mat guide(const cv::Mat& observed, Motion motion) {
    const int h = motion.length/2;
    cv::Mat x;
    observed.convertTo(x, CV_32F);
    if (motion.dx && motion.dy) {
        const auto lines = rays(x.size(), motion);
        cv::parallel_for_(cv::Range(0, static_cast<int>(lines.size())), [&](cv::Range range) {
            for (int j = range.start; j < range.end; ++j) {
                System system(lines[j].size, h, 0., .003);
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
            System system(x.cols, h, freq/(end-begin), .001);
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

std::vector<Candidate> restore(const cv::Mat& observed) {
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
        auto out = project(observed, guide(observed,motion), motion);
        if (out.empty() || cv::norm(out,observed,cv::NORM_INF) == 0.) continue;
        candidates.push_back({motion,out});
    }
    return candidates;
}
}  // namespace portrait_shutter
