// Projection onto the convex hull of six measured portrait coordinates.
// The combination gives an upper distance bound, the separating plane a lower one.
#include <algorithm>
#include <cmath>

namespace {
constexpr int features = 6, maxSites = 96;
double dot(const double *a, const double *b) noexcept {
    double z = 0.;
    for (int k = 0; k < features; ++k) z += a[k]*b[k];
    return z;
}
bool valid(const double *a, int rows) noexcept {
    if (!a) return false;
    for (int i = 0; i < features*rows; ++i)
        if (!(std::abs(a[i]) <= 1000.)) return false;
    return true;
}
}

extern "C" __declspec(dllexport) int exterior_support(
    int n, const double *sites, int count, const double *goals,
    double *weights, double *bounds) noexcept {
    if (n < 1 || n > maxSites || count < 1 || count > 1024 || !weights || !bounds ||
        !valid(sites, n) || !valid(goals, count)) return 1;
    for (int row = 0; row < count; ++row) {
        double v[maxSites][features];
        double *w = weights+row*n, *b = bounds+row*3;
        int seed = 0;
        for (int i = 0; i < n; ++i) {
            w[i] = 0.;
            for (int k = 0; k < features; ++k)
                v[i][k] = sites[i*features+k]-goals[row*features+k];
            if (dot(v[i], v[i]) < dot(v[seed], v[seed])) seed = i;
        }
        w[seed] = 1.;
        // Pairwise Frank-Wolfe with an exact line search and a finite budget.
        // Even at the iteration cap the caller receives a valid interval.
        for (int step = 0; ; ++step) {
            double y[features]{};
            for (int i = 0; i < n; ++i) if (w[i] > 0.)
                for (int k = 0; k < features; ++k) y[k] += w[i]*v[i][k];
            int enter = 0, leave = -1;
            double low = dot(v[0], y), high = 0.;
            for (int i = 0; i < n; ++i) {
                double slope = dot(v[i], y);
                if (slope < low) { enter = i; low = slope; }
                if (w[i] > 0. && (leave < 0 || slope > high)) {
                    leave = i;
                    high = slope;
                }
            }
            double upper = std::sqrt(dot(y, y));
            b[0] = upper > 0. ? std::clamp(low/upper, 0., upper) : 0.;
            b[1] = upper;
            b[2] = step;
            if (upper-b[0] <= 1.e-7 || step >= 1024 || high <= low || leave < 0) break;
            double diff[features];
            for (int k = 0; k < features; ++k) diff[k] = v[enter][k]-v[leave][k];
            double denominator = dot(diff, diff);
            if (denominator < 1.e-24) break;
            double move = std::min(w[leave], (high-low)/denominator);
            w[leave] -= move;
            w[enter] += move;
        }
    }
    return 0;
}