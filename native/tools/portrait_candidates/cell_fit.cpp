// Local photometric registration of a decoder draft *before* camera projection.
// No OpenCV, model runtime, filesystem, or network dependency.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Vec = std::vector<double>;
constexpr int side = 512;
constexpr int channels = 3;  // sample x, sample y, smooth illumination
constexpr double tone = 8.0;
constexpr double knee = 16.0;
struct Row {
    int start;
    double residual, weight;
    std::array<double, 12> jac;
};

double dot(const Vec& a, const Vec& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

class Fit {
    const int n, pitch, block;
    const double stiffness;
    const std::uint8_t* low;
    Vec gray;
    std::vector<Row> rows;
    std::array<int, 12> offset{};
    std::vector<std::array<double, 4>> basis;
    static double luma(const std::uint8_t* p) {
        return .114*p[0] + .587*p[1] + .299*p[2];
    }

    // Integrate the displaced draft and its derivatives across each sensor
    // footprint. Never interpolate an already downsampled approximation.
    double linearize(const Vec& state, float* flow = nullptr) {
        double cost = 0;
        for (int y=0; y<n; ++y) for (int x=0; x<n; ++x) {
            auto& row = rows[y*n+x];
            row.start = channels*(y*pitch+x);
            row.jac.fill(0.);
            double sum = 0.;
            const auto* z = &state[row.start];
            for (int i=0; i<block; ++i) for (int j=0; j<block; ++j) {
                const auto& w = basis[i*block+j];
                double dx=0, dy=0, light=0;
                for (int k=0; k<4; ++k) {
                    const auto* p = z + offset[3*k];
                    dx += w[k]*p[0];
                    dy += w[k]*p[1];
                    light += w[k]*p[2];
                }
                const int xx = x*block+j, yy = y*block+i;
                if (flow) {
                    flow[2*(yy*side+xx)] = static_cast<float>(dx);
                    flow[2*(yy*side+xx)+1] = static_cast<float>(dy);
                }
                const double sx=std::clamp(xx+dx,0.,side-1.);
                const double sy=std::clamp(yy+dy,0.,side-1.);
                const int a=std::min(side-2,static_cast<int>(sx));
                const int b=std::min(side-2,static_cast<int>(sy));
                const auto* px=&gray[b*side+a];
                const double u=sx-a, v=sy-b;
                const double top=px[0]+u*(px[1]-px[0]);
                const double bottom=px[side]+u*(px[side+1]-px[side]);
                sum += top + v*(bottom-top) + tone*light;
                const double gx=(1-v)*(px[1]-px[0])+v*(px[side+1]-px[side]);
                const double gy=bottom-top;
                for (int k=0; k<4; ++k) {
                    row.jac[3*k] += gx*w[k];
                    row.jac[3*k+1] += gy*w[k];
                    row.jac[3*k+2] += tone*w[k];
                }
            }
            for (double& h:row.jac) h /= block*block;
            row.residual = sum/(block*block)-luma(low+3*(y*n+x));
            const double r=std::abs(row.residual);
            row.weight=knee/std::max(knee,r);
            cost += r<=knee ? r*r : knee*(2*r-knee);
        }
        return cost;
    }

    // Quadratic penalties for bending the draft and changing illumination.
    void regularize(const Vec& x, Vec& h) const {
        for (int i=0; i<pitch*pitch; ++i) {
            for (int c=0; c<3; ++c) {
                const int j=channels*i+c;
                const double alpha=c==2 ? 14. : stiffness;
                const double beta=c==2 ? 65. : 3.5*stiffness;
                h[j] += alpha*x[j];
                auto link=[&](int k) {
                    const double diff=beta*(x[j]-x[k]);
                    h[j]+=diff;
                    h[k]-=diff;
                };
                if (i%pitch) link(j-channels);
                if (i>=pitch) link(j-channels*pitch);
            }
        }
    }

    // Apply the weighted normal equations without allocating a dense matrix.
    void apply(const Vec& x, Vec& h, bool gradient) const {
        std::fill(h.begin(),h.end(),0.);
        regularize(x,h);
        for (const Row& row:rows) {
            double f=gradient ? row.residual : 0.;
            if (!gradient) {
                for (int k=0;k<12;++k) f+=row.jac[k]*x[row.start+offset[k]];
            }
            f*=row.weight;
            for (int k=0;k<12;++k) h[row.start+offset[k]]+=f*row.jac[k];
        }
    }

    // Map vertices in raster order. Each new value lies in the intersection
    // of the two preceding edge constraints (their midpoint is feasible).
    void constrain(Vec& z) const {
        const double limit=.43*block;
        for (int y=0;y<pitch;++y) for (int x=0;x<pitch;++x) {
            const int j=3*(y*pitch+x);
            z[j+2]=std::clamp(z[j+2],-4.,4.);
            double scale=std::min(1.,(.7*block)/std::max(.001,std::hypot(z[j],z[j+1])));
            z[j]*=scale;
            z[j+1]*=scale;
            if (!x && !y) continue;
            const int a=j-(x?3:3*pitch), b=j-(y?3*pitch:3);
            const double cx=(z[a]+z[b])*.5, cy=(z[a+1]+z[b+1])*.5;
            const double dx=z[j]-cx, dy=z[j+1]-cy;
            const double den=dx*dx+dy*dy;
            if (den<1.e-16) continue;
            const double ex=z[a]-cx, ey=z[a+1]-cy;
            const double cross=std::abs(ex*dx+ey*dy);
            const double slack=std::max(0.,limit*limit-ex*ex-ey*ey);
            const double t=std::min(1.,(std::sqrt(cross*cross+den*slack)-cross)/den);
            z[j]=cx+t*dx;
            z[j+1]=cy+t*dy;
        }
    }

public:
    Fit(int count, double rigidity, const std::uint8_t* raw, const std::uint8_t* image)
        : n(count), pitch(n+1), block(side/n), stiffness(rigidity), low(raw),
          gray(side*side), rows(n*n), basis(block*block) {
        for (int i=0;i<side*side;++i) gray[i]=luma(image+i*3);
        for (int k=0;k<12;++k) offset[k]=k%6+3*pitch*(k/6);
        for (int i=0;i<block;++i) for(int j=0;j<block;++j) {
            const double u=(j+.5)/block, v=(i+.5)/block;
            basis[i*block+j]={(1-u)*(1-v),u*(1-v),(1-u)*v,u*v};
        }
    }

    void solve(float* flow, double* report) {
        const int size=channels*pitch*pitch;
        Vec z(size),r(size),p(size),h(size),step(size),trial(size);
        double value=linearize(z);
        report[0]=value/(n*n);
        int accepted=0;
        for (int outer=0;outer<5;++outer) {
            apply(z,r,true);
            for (double& v:r) v=-v;
            p=r;
            std::fill(step.begin(),step.end(),0.);
            double rr=dot(r,r);
            const double stop=std::max(1.e-12,1.e-6*rr);
            for (int it=0;it<32 && rr>stop;++it) {
                apply(p,h,false);
                const double alpha=rr/dot(p,h);
                for(int j=0;j<size;++j) {
                    step[j]+=alpha*p[j];
                    r[j]-=alpha*h[j];
                }
                const double next=dot(r,r);
                for(int j=0;j<size;++j) p[j]=r[j]+(next/rr)*p[j];
                rr=next;
            }
            bool better=false;
            for (double t:{1.,.5,.25}) {
                for(int j=0;j<size;++j) trial[j]=z[j]+t*step[j];
                constrain(trial);
                std::fill(h.begin(),h.end(),0.);
                regularize(trial,h);
                const double proposal=linearize(trial)+dot(trial,h);
                if (proposal<value-1.e-9) {
                    value=proposal;
                    z.swap(trial);
                    better=true;
                    ++accepted;
                    break;
                }
            }
            if (!better) break;
        }
        report[1]=value/(n*n);
        report[2]=accepted;
        linearize(z,flow);
    }
};
} // namespace

// Caller supplies contiguous BGR8 buffers, 512x512x2 float displacement
// output and three doubles (initial objective, final objective, iterations).
extern "C" __declspec(dllexport) int portrait_cell_fit(
    int n, double stiffness, const std::uint8_t* raw, const std::uint8_t* draft,
    float* flow, double* report) noexcept {
    if ((n!=32 && n!=64 && n!=128) || !(stiffness>=.2 && stiffness<=64.)
        || !raw || !draft || !flow || !report) return 1;
    try {
        Fit(n,stiffness,raw,draft).solve(flow,report);
        return 0;
    } catch (...) { return 2; }
}
