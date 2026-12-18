// Bottleneck representatives for mutually distinguishable portrait hypotheses.
// Every admissible clique must inject into the result at a common cost bound.
// The caller supplies the symmetric, reference-independent pairwise costs.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

namespace {
using Mask = std::uint32_t;
constexpr unsigned capacity = 27;
constexpr Mask bit(unsigned i) { return Mask{1} << i; }

unsigned pop(Mask& set) {
    const auto i = std::countr_zero(set);
    set &= set-1;
    return i;
}

struct Cover {
    unsigned n;
    const Mask* edges;
    const double* costs;
    Mask eligible;
    std::vector<Mask> groups;
    int width = 0;
    std::array<Mask, capacity> options{};

    void enumerate(Mask selected, Mask free, Mask excluded) {
        if (!free) {
            if (!excluded) {
                groups.push_back(selected);
                width = std::max(width, std::popcount(selected));
            }
            return;
        }
        Mask pivots = free | excluded;
        int best = -1;
        Mask branch = 0;
        while (pivots) {
            const Mask near = edges[pop(pivots)];
            const int degree = std::popcount(free & near);
            if (degree > best) {
                best = degree;
                branch = free & ~near;
            }
        }
        while (branch) {
            unsigned i = pop(branch);
            enumerate(selected | bit(i), free & edges[i], excluded & edges[i]);
            free &= ~bit(i);
            excluded |= bit(i);
        }
    }

    // Each search finds an augmenting path. Visited output vertices must be
    // shared across all recursive calls for this one augmentation.
    bool assign(int source, std::array<int,capacity>& owner, Mask& visited) const {
        Mask choices = options[source];
        while (choices & ~visited) {
            const auto j = std::countr_zero(choices & ~visited);
            visited |= bit(j);
            if (owner[j] < 0 || assign(owner[j],owner,visited)) {
                owner[j] = source;
                return true;
            }
        }
        return false;
    }

    bool feasible(Mask target, double radius) {
        for (Mask remaining = eligible; remaining;) {
            const unsigned i = pop(remaining);
            Mask valid = 0;
            for (Mask subset=target; subset;) {
                const unsigned j = pop(subset);
                if (costs[n*i+j] <= radius) valid |= bit(j);
            }
            if (!valid) return false;
            options[i] = valid;
        }
        for (Mask group : groups) {
            if (group == target) continue;
            std::array<int,capacity> owner;
            owner.fill(-1);
            while (group) {
                Mask seen = 0;
                if (!assign(pop(group), owner, seen)) return false;
            }
        }
        return true;
    }

    Mask solve(double* stats) {
        enumerate(0, eligible, 0);
        // Every allowed group extends to a maximal one. Restricting its
        // matching covers each subgroup. The largest group forces the output
        // to be at least that large, and pairwise separation forbids more.
        std::stable_sort(groups.begin(),groups.end(),[](Mask a, Mask b) {
            return std::popcount(a) > std::popcount(b);
        });
        double best = std::numeric_limits<double>::infinity(), avg = best;
        Mask answer = 0;
        for (Mask target : groups) {
            if (std::popcount(target) < width) break;
            double total = 0., lower = 0.;
            std::vector<double> levels;
            for (Mask rest=eligible;rest;) {
                unsigned i = pop(rest);
                double nearest = std::numeric_limits<double>::infinity();
                for (Mask subset=target;subset;) {
                    double value = costs[i*n+pop(subset)];
                    levels.push_back(value);
                    nearest = std::min(nearest,value);
                }
                total += nearest;
                lower = std::max(lower,nearest);
            }
            if (lower > best) continue;
            std::sort(levels.begin(),levels.end());
            levels.erase(std::unique(levels.begin(),levels.end()),levels.end());
            auto lo = std::lower_bound(levels.begin(),levels.end(),lower);
            auto hi = std::upper_bound(lo,levels.end(),best);
            if (lo==hi || !feasible(target,*(hi-1))) continue;
            --hi;
            while (lo < hi) {
                auto mid=lo+(hi-lo)/2;
                if (feasible(target,*mid)) hi=mid;
                else lo=mid+1;
            }
            const double mean=total/std::popcount(eligible);
            if (std::tuple(*lo,mean,target) < std::tuple(best,avg,answer)) {
                best=*lo;
                avg=mean;
                answer=target;
            }
        }
        stats[0]=best;
        stats[1]=avg;
        stats[2]=static_cast<double>(groups.size());
        return answer;
    }
};
} // namespace

// n rows of bit masks and an n*n row-major matrix. Returns zero on invalid
// data. stats receives bottleneck, mean nearest cost and maximal-group count.
extern "C" __declspec(dllexport) std::uint32_t portrait_injective_cover(
    unsigned n, const std::uint32_t* edges, const double* costs,
    std::uint32_t eligible, double* stats) noexcept {
    if (!n || n>capacity || !edges || !costs || !eligible || eligible>>n || !stats) return 0;
    for (unsigned i=0;i<n;++i) {
        if (edges[i]>>n || (edges[i]&bit(i)) || costs[i*n+i]!=0.) return 0;
        for (unsigned j=0;j<n;++j) {
            const double value=costs[i*n+j];
            if (!(value>=0. && value<=1.e12) || value!=costs[j*n+i] ||
                bool(edges[i]&bit(j))!=bool(edges[j]&bit(i))) return 0;
        }
    }
    try {
        Cover solver{n,edges,costs,eligible,{}};
        return solver.solve(stats);
    } catch (...) {
        return 0;
    }
}
