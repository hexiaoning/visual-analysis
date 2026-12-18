#include "representative_set.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace portrait_selection {
namespace {
using Mask = std::uint64_t;
using Row = std::vector<double>;

unsigned take(Mask& bits) {
    const unsigned i = std::countr_zero(bits);
    bits &= bits - 1;
    return i;
}

double distance(const FaceShape& a, const FaceShape& b) {
    double sum = 0;
    for (unsigned i = 0; i < a.size(); ++i) {
        const double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return std::sqrt(sum / a.size());
}

void validate(std::span<const FaceShape> rows) {
    for (const auto& row : rows)
        for (const auto value : row)
            if (!std::isfinite(value) || std::abs(value) > 1.e6)
                throw std::invalid_argument("Invalid normalized landmark measurement");
}

struct Search {
    std::span<const Mask> edges;
    std::vector<Row> costs;
    Row weights;
    Row floors;
    std::vector<Row> scratch;
    Mask answer = 0;
    double loss = std::numeric_limits<double>::infinity();
    double tail = std::numeric_limits<double>::infinity();
    Mask visited = 0;
    Mask limit;
    bool exact = true;

    Search(std::span<const FaceShape> shapes, std::span<const Mask> distinct, Mask eligible,
           std::span<const FaceShape> offsets, Mask budget) : edges(distinct), limit(budget) {
        FaceShape center{};
        for (unsigned i = 0; i < 5; ++i)
            for (unsigned j = 0; j < center.size(); ++j)
                center[j] += shapes[i][j];
        for (auto& value : center) value /= 5;
        std::vector<FaceShape> targets;
        for (auto row : offsets) {
            for (unsigned j = 0; j < center.size(); ++j) row[j] += center[j];
            targets.push_back(row);
            weights.push_back(.6 / offsets.size());
        }
        for (auto row : shapes) {
            targets.push_back(row);
            weights.push_back(.4 / shapes.size());
        }
        floors.assign(targets.size(), loss);
        for (unsigned i = 0; i < shapes.size(); ++i) {
            Row row;
            for (unsigned j = 0; j < targets.size(); ++j) {
                row.push_back(distance(shapes[i], targets[j]));
                if ((eligible >> i) & 1) floors[j] = std::min(floors[j], row.back());
            }
            costs.push_back(std::move(row));
        }
        scratch.assign(shapes.size() + 1, Row(targets.size(), loss));
    }

    void extend(Row& out, const Row& row, unsigned candidate) const {
        const auto& added = costs[candidate];
        for (unsigned j = 0; j < row.size(); ++j) out[j] = std::min(row[j], added[j]);
    }

    std::pair<double, double> score(const Row& row) const {
        double mean = 0, worst = 0;
        for (unsigned j = 0; j < row.size(); ++j) {
            mean += row[j] * weights[j];
            worst = std::max(worst, row[j] - floors[j]);
        }
        return {mean, worst};
    }

    // Every added compatible portrait weakly reduces every distance. An optimum
    // therefore exists among maximal cliques. Incremental minima are exact for
    // each path. The optimistic bound permits all remaining choices at once.
    void visit(Mask options, Mask blocked, Mask chosen, unsigned depth) {
        if (visited >= limit) {
            exact = false;
            return;
        }
        ++visited;
        const auto& row = scratch[depth];
        if (!options) {
            if (blocked) return;
            const auto [mean, worst] = score(row);
            if (std::tuple(mean, worst, -std::popcount(chosen), chosen) <
                std::tuple(loss, tail, -std::popcount(answer), answer)) {
                answer = chosen;
                loss = mean;
                tail = worst;
            }
            return;
        }
        auto& next = scratch[depth + 1];
        if (answer && std::popcount(options) <= 6) {
            next = row;
            for (Mask m = options; m;) extend(next, next, take(m));
            if (score(next).first > loss) return;
        }
        Mask free = options;
        int most = -1;
        for (Mask m = options | blocked; m;) {
            const Mask adjacent = edges[take(m)] & options;
            if (std::popcount(adjacent) > most) {
                most = std::popcount(adjacent);
                free = options ^ adjacent;
            }
        }
        while (free && exact) {
            const unsigned i = take(free);
            const Mask bit = Mask{1} << i;
            options ^= bit;
            extend(next, row, i);
            visit(options & edges[i], blocked & edges[i], chosen | bit, depth + 1);
            blocked |= bit;
        }
    }

    RepresentativeSet ordered() {
        RepresentativeSet result{{}, loss, tail, visited, exact};
        // Show a broadly representative example first, then fill the largest
        // remaining gaps. This changes only presentation order.
        Row row = scratch.front(), next = row;
        for (Mask todo = answer; todo;) {
            unsigned pick = 0;
            auto best = std::pair(std::numeric_limits<double>::infinity(), 0.);
            for (Mask m = todo; m;) {
                const unsigned i = take(m);
                extend(next, row, i);
                const auto value = score(next);
                if (value < best) {
                    pick = i;
                    best = value;
                }
            }
            extend(row, row, pick);
            result.indices.push_back(pick);
            todo ^= Mask{1} << pick;
        }
        return result;
    }
};
}

Mask center_options(std::span<const FaceShape> shapes, std::span<const Mask> distinct,
                    Mask eligible, Mask previous, Mask& fixed) {
    const auto n = shapes.size();
    if (n < 5 || n > 64 || n != distinct.size() || !previous || (previous & ~eligible) ||
        (n < 64 && eligible >> n))
        throw std::invalid_argument("Invalid previous selection");
    validate(shapes);
    FaceShape center{};
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = 0; j < center.size(); ++j)
            center[j] += shapes[i][j];
    for (auto& value : center) value /= 5;
    std::vector<std::pair<double, unsigned>> ranked;
    for (Mask m = previous; m;) {
        const unsigned id = take(m);
        const Mask others = previous ^ (Mask{1} << id);
        if ((distinct[id] & previous) != others)
            throw std::invalid_argument("Previous results are not mutually distinct");
        ranked.emplace_back(distance(center, shapes[id]), id);
    }
    std::sort(ranked.begin(), ranked.end());
    Mask all = eligible;
    fixed = 0;
    for (unsigned j = 0; j < 2 && j < ranked.size(); ++j) {
        const unsigned id = ranked[j].second;
        const Mask bit = Mask{1} << id;
        fixed |= bit;
        all &= distinct[id] | bit;
    }
    return all;
}

RepresentativeSet select_representatives(std::span<const FaceShape> shapes, std::span<const Mask> distinct,
                                         Mask eligible, std::span<const FaceShape> calibration, Mask node_limit) {
    const auto n = shapes.size();
    if (n < 5 || n > 64 || distinct.size() != n || !eligible || calibration.empty() ||
        calibration.size() > 4096 || node_limit < n + 1)
        throw std::invalid_argument("Invalid portrait set or calibration size");
    const Mask valid = n == 64 ? ~Mask{} : (Mask{1} << n) - 1;
    if (eligible & ~valid) throw std::invalid_argument("Out-of-range eligibility");
    for (unsigned i = 0; i < n; ++i) {
        if ((distinct[i] & ~valid) || ((distinct[i] >> i) & 1))
            throw std::invalid_argument("Out-of-range or self edge");
        for (Mask m = distinct[i]; m;)
            if (!((distinct[take(m)] >> i) & 1)) throw std::invalid_argument("Asymmetric difference graph");
    }
    validate(shapes);
    validate(calibration);
    Search search(shapes, distinct, eligible, calibration, node_limit);
    search.visit(eligible, 0, 0, 0);
    return search.ordered();
}
}
