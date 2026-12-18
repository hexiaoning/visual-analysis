// Conditional texture coefficients in the training-sample basis. Each
// column is a camera observation of a proposed patch minus the input.
// Project the update onto the zero-sum subspace, preserving the local mean.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" __declspec(dllexport) int surface_condition(
    int n, int m, int count, const double* observations, double noise,
    const double* seeds, double* weights) noexcept {
    if (!observations || !seeds || !weights || n < 2 || n > 256 || m < 1 || m > 512 ||
        count < 1 || count > 32 || !(noise >= .01 && noise <= 1000.)) return -1;
    try {
        std::vector<double> gram(n*n), mean(m), rhs(n);
        const double ridge = (n-1)*noise*noise;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                const double v = observations[i*m+j];
                if (!(std::abs(v) <= 4096.)) return -1;
                mean[j] += v/n;
            }
        }
        // Factor the centered, regularized normal matrix once for all seeds.
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double v = i == j ? ridge : 0.;
                for (int k = 0; k < m; ++k)
                    v += (observations[i*m+k]-mean[k]) * (observations[j*m+k]-mean[k]);
                for (int k = 0; k < j; ++k)
                    v -= gram[i*n+k]*gram[j*n+k];
                if (i == j && !(v > 0.)) return -2;
                gram[i*n+j] = (i == j) ? std::sqrt(v) : v / gram[j*n+j];
            }
        }
        std::vector<double> projected(m);
        for (int a = 0; a < count; ++a) {
            const double* seed = seeds + a*n;
            std::fill(projected.begin(), projected.end(), 0.);
            double sum = 0.;
            for (int i = 0; i < n; ++i) {
                if (!(std::abs(seed[i]) <= 32.)) return -1;
                sum += seed[i];
                for (int k = 0; k < m; ++k) projected[k] += seed[i]*observations[i*m+k];
            }
            if (std::abs(sum-1.) > 1.e-7) return -1;
            for (int i = 0; i < n; ++i) {
                double v = 0.;
                for (int k = 0; k < m; ++k)
                    v += (observations[i*m+k]-mean[k])*projected[k];
                for (int j = 0; j < i; ++j) v -= gram[i*n+j]*rhs[j];
                rhs[i] = v/gram[i*n+i];
            }
            double bias = 0.;
            for (int i = n-1; i >= 0; --i) {
                double v = rhs[i];
                for (int j = i+1; j < n; ++j) v -= gram[j*n+i]*rhs[j];
                rhs[i] = v/gram[i*n+i];
                bias += rhs[i]/n;
            }
            for (int i = 0; i < n; ++i)
                weights[a*n+i] = seed[i] - rhs[i] + bias;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}
