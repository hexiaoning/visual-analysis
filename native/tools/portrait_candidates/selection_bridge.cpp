#include "representative_set.h"
#include <algorithm>
#include <cstring>

using namespace portrait_selection;

// Test adapter for the Python research harness. The selector has no dependency
// on Python, image libraries, files or the network.
extern "C" __declspec(dllexport) int select_faces(
    unsigned n, const double* shapes, const std::uint64_t* edges, std::uint64_t eligible,
    unsigned m, const double* residual, std::uint64_t limit, unsigned* result, double* stats) noexcept {
    if (!n || n > 64 || !m || m > 4096 || !shapes || !edges || !residual || !result || !stats) return -1;
    try {
        std::vector<FaceShape> x(n), y(m);
        for (unsigned i = 0; i < n; ++i) std::copy_n(shapes + 6*i, 6, x[i].begin());
        for (unsigned i = 0; i < m; ++i) std::copy_n(residual + 6*i, 6, y[i].begin());
        auto answers = select_representatives(x, {edges,n}, eligible, y, limit);
        std::copy(answers.indices.begin(), answers.indices.end(), result);
        stats[0] = answers.mean_distance;
        stats[1] = answers.worst_excess;
        stats[2] = static_cast<double>(answers.visited);
        stats[3] = answers.exact ? 1. : 0.;
        return static_cast<int>(answers.indices.size());
    } catch (...) {
        return -1;
    }
}

extern "C" __declspec(dllexport) int fixed_centers(
    unsigned n, const double* shapes, const std::uint64_t* edges, std::uint64_t eligible,
    std::uint64_t previous, std::uint64_t* out) noexcept {
    if (!n || n > 64 || !shapes || !edges || !out) return -1;
    try {
        std::vector<FaceShape> x(n);
        for (unsigned i = 0; i < n; ++i) std::copy_n(shapes + 6*i, 6, x[i].begin());
        out[0] = center_options(x, {edges, n}, eligible, previous, out[1]);
        return 0;
    } catch (...) {
        return -1;
    }
}