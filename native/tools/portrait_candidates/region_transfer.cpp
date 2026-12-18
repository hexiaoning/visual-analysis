// Search the Cartesian product of observed facial regions. All parent
// indices belong to a single input. A proxy margin is only a proposal;
// the finished image has to pass the original whole-image graph again.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
struct Option {
    int eye, nose, mouth;
    double margin, seam;
    std::array<double, 6> state;
};

double squared(const double* a, const double* b) {
    double result = 0.;
    for (int k = 0; k < 6; ++k) {
        double d = a[k] - b[k];
        result += d * d;
    }
    return result / 6.;
}

bool bounded(const double* p, int size, double low, double high) {
    return std::all_of(p, p + size, [=](double x) { return x >= low && x <= high; });
}
}

extern "C" __declspec(dllexport) int transfer_plan(
    int n, const double* states, const double* visibility, const double* drift,
    const int* valid, const int* retained, int limit, int* indices, double* scores) noexcept {
    if (n < 1 || n > 64 || limit < 0 || limit > 48 || !states || !visibility ||
        !drift || !valid || !retained || !indices || !scores) return -1;
    const int stride = n * n;
    if (!bounded(states, 6*n, -100., 100.) ||
        !bounded(visibility, 3*stride, 0., 1.e5) || !bounded(drift, 2*stride, 0., 1.e5)) return -1;
    try {
        std::vector<int> pool, fixed, missing;
        for (int i = 0; i < n; ++i) {
            if (valid[i] < 0 || valid[i] > 1 || retained[i] < 0 || retained[i] > valid[i]) return -1;
            if (!valid[i]) continue;
            pool.push_back(i);
            (retained[i] ? fixed : missing).push_back(i);
        }
        if (fixed.empty()) return -1;
        if (missing.empty() || !limit) return 0;
        std::vector<Option> options;
        for (int a : pool) for (int b : pool) {
            const double upper = drift[a*n+b];
            if (upper > 1.) continue;
            for (int c : pool) {
                const double lower = drift[stride+b*n+c];
                if (lower > 1. || (a == b && b == c)) continue;
                double margin = 4.;
                for (int j : fixed) {
                    const double gap = std::max({visibility[a*n+j], visibility[stride+b*n+j],
                                                 visibility[2*stride+c*n+j]});
                    margin = std::min(margin, gap);
                    if (margin < .94) break;
                }
                if (margin < .94) continue;
                options.push_back({a, b, c, margin, upper*upper + lower*lower,
                    {states[a*6], states[a*6+1], states[b*6+2],
                     states[c*6+3], states[c*6+4], states[c*6+5]}});
            }
        }

        // Reduce the largest repairable squared deficit first. Discount
        // repeated targets because the regional prediction is approximate.
        std::vector<double> gap(n, std::numeric_limits<double>::infinity());
        std::vector<int> used(n, 0);
        for (int i : missing) for (int j : fixed)
            gap[i] = std::min(gap[i], squared(states+i*6, states+j*6));
        int count = 0;
        while (count < limit && !options.empty()) {
            double best = 0.;
            int winner = -1, target = -1;
            for (int i : missing) {
                if (gap[i] < 1.e-10) continue;
                const double weight = 1. / (1. + used[i]);
                for (int k = 0; k < static_cast<int>(options.size()); ++k) {
                    const auto& o = options[k];
                    const double benefit = gap[i] - squared(states+i*6, o.state.data());
                    if (benefit <= 0.) continue;
                    const double score = weight * benefit * std::min(1., o.margin/1.12)
                        / (1. + .25*o.seam);
                    if (score > best) {
                        best = score;
                        winner = k;
                        target = i;
                    }
                }
            }
            if (winner < 0) break;
            const Option chosen = options[winner];
            int* out = indices + count*4;
            out[0] = chosen.eye;
            out[1] = chosen.nose;
            out[2] = chosen.mouth;
            out[3] = target;
            scores[3*count] = chosen.margin;
            scores[3*count+1] = chosen.seam;
            scores[3*count+2] = best;
            ++used[target];
            ++count;
            for (int i : missing) {
                const double next = squared(states+i*6, chosen.state.data());
                gap[i] = std::min(gap[i], next);
            }
            options.erase(std::remove_if(options.begin(), options.end(), [&](const Option& o) {
                return squared(o.state.data(), chosen.state.data()) < .0025;
            }), options.end());
        }
        return count;
    } catch (...) {
        return -2;
    }
}
