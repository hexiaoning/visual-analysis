// Continuous coverage of all chords between measured facial hypotheses.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using Mask = std::uint32_t;
constexpr int capacity = 31;
constexpr int dim = 6;
int first(Mask pool) noexcept { return std::countr_zero(pool); }

struct Cost {
    double worst = -1., average = 0., t = 0.;
    int a = -1, b = -1;
    void observe(double value, int i, int j, double u) noexcept {
        if (value > worst) {
            worst = value;
            a = i;
            b = j;
            t = u;
        }
    }
};

struct Search {
    double d[capacity][capacity]{};
    Mask targets, best = 0;
    const Mask* graph;
    Cost minimum{};
    int checked = 0;

    // Squared distance to site i at (1-t)a + tb is
    // da[i] + t*(db[i]-da[i]) - t*(1-t)*dab.
    // The common quadratic cancels when finding the nearest site.
    void segment(int a, int b, Mask sites, Cost& score) const noexcept {
        const double length = d[a][b];
        for (Mask rest = sites; rest; rest &= rest-1) {
            int i = first(rest);
            double low = 0., high = 1.;
            for (Mask others = sites; others && low < high; others &= others-1) {
                int j = first(others);
                if (j == i) continue;
                double left = d[a][i]-d[a][j], right = d[b][i]-d[b][j];
                if (left == 0. && right == 0.) {
                    if (i > j) high = 0.; // duplicate lines count only once
                } else if (left >= 0. && right >= 0.) {
                    high = 0.;
                } else if (left > 0.) {
                    low = std::max(low, left/(left-right));
                } else if (right > 0.) {
                    high = std::min(high, left/(left-right));
                }
            }
            if (low >= high) continue;
            auto square = [&](double t) {
                return std::max(0., (1.-t)*d[a][i]+t*d[b][i]-t*(1.-t)*length);
            };
            // A convex quadratic reaches its maximum at one end of this
            // interval. Simpson integration is exact for its mean.
            double l = square(low), h = square(high);
            score.observe(l, a, b, low);
            score.observe(h, a, b, high);
            score.average += (high-low)*(l+4.*square(.5*(low+high))+h)/6.;
        }
    }

    void visit(Mask sites) noexcept {
        ++checked;
        Cost cost;
        int count = 0;
        for (Mask rest = targets; rest; rest &= rest-1) {
            int a = first(rest);
            if (std::has_single_bit(targets)) segment(a, a, sites, cost);
            for (Mask pair = rest & (rest-1); pair; pair &= pair-1) {
                segment(a, first(pair), sites, cost);
                if (best && cost.worst > minimum.worst) return;
                ++count;
            }
        }
        if (count) cost.average /= count;
        if (!best || cost.worst < minimum.worst ||
            (cost.worst == minimum.worst && cost.average < minimum.average)) {
            minimum = cost;
            best = sites;
        }
    }

    void enumerate(Mask selected, Mask remaining, Mask skipped, int slots) noexcept {
        if (!slots || !remaining) {
            if (selected && (!slots || !skipped)) visit(selected);
            return;
        }
        // If slots remain, only maximal cliques are needed. At the budget
        // boundary test every clique, even if an omitted site could join.
        while (remaining) {
            int i = first(remaining);
            Mask bit = Mask(1) << i;
            remaining ^= bit;
            enumerate(selected | bit, remaining & graph[i], skipped & graph[i], slots-1);
            skipped |= bit;
            if (std::popcount(remaining) < slots && (remaining & graph[i]) == remaining)
                break;
        }
    }
};
}

// Output: worst RMS, integrated RMS, chord endpoints, fraction, sets visited.
extern "C" __declspec(dllexport) std::uint32_t path_cover(int n, const double* points,
        const std::uint32_t* graph, std::uint32_t eligible, std::uint32_t targets, int slots,
        std::uint32_t fixed, double* output) noexcept {
    if (!points || !graph || !output || n < 1 || n > capacity || !eligible ||
        eligible >> n || !targets || targets >> n || slots < 1 || slots > n || (fixed & ~eligible) ||
        std::popcount(fixed) > slots) return 0;
    Search s{};
    s.graph = graph;
    s.targets = targets;
    Mask remaining = eligible & ~fixed;
    for (int i = 0; i < n; ++i) {
        if (graph[i] >> n || ((graph[i] >> i) & 1u)) return 0;
        if ((fixed >> i) & 1u) {
            if ((fixed & graph[i]) != (fixed ^ (Mask(1) << i))) return 0;
            remaining &= graph[i];
        }
        for (int k = 0; k < dim; ++k)
            if (!(std::abs(points[i*dim+k]) <= 1000.)) return 0;
        for (int j = 0; j < i; ++j) {
            if (((graph[i] >> j) & 1u) != ((graph[j] >> i) & 1u)) return 0;
            double sum = 0.;
            for (int k = 0; k < dim; ++k) {
                double diff = points[i*dim+k]-points[j*dim+k];
                sum += diff*diff;
            }
            s.d[i][j] = s.d[j][i] = sum/dim;
        }
    }
    s.enumerate(fixed, remaining, 0, slots-std::popcount(fixed));
    if (!s.best) return 0;
    output[0] = std::sqrt(s.minimum.worst);
    output[1] = std::sqrt(s.minimum.average);
    output[2] = s.minimum.a;
    output[3] = s.minimum.b;
    output[4] = s.minimum.t;
    output[5] = s.checked;
    return s.best;
}