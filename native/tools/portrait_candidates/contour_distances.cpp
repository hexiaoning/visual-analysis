// Reference-free comparison between rendered, aligned BGR portraits.
// The guide and all hypotheses share exact 16x16 quantized means. Analyze
// finer scales, preserving contour polarity and local contrast separately.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Image = std::vector<float>;
constexpr int side = 512;

Image luma(const std::uint8_t* bgr) {
    Image result(side*side);
    for (int i=0; i<side*side; ++i) {
        const auto* p = bgr+3*i;
        result[i] = (29*p[0]+150*p[1]+77*p[2])*(1.f/256.f);
    }
    return result;
}

Image half(const Image& src, int n) {
    Image dst((n/2)*(n/2));
    for (int i=0;i<n;i+=2) {
        for (int j=0;j<n;j+=2) {
            const auto* p = &src[i*n+j];
            dst[(i/2)*(n/2)+j/2] = .25f*((p[0]+p[1])+(p[n]+p[n+1]));
        }
    }
    return dst;
}

using Cell = std::array<double,8>;
struct Window { int x, y, width, height; };

void add_scale(const Image& src, int stride, std::vector<double>& features) {
    const int n=side/stride;
    // Each output cell describes a 16px square, using softly distributed
    // votes. Half-cell edges overlap so position changes are continuous.
    constexpr Window regions[]={{120,152,272,120},{168,240,176,104},
                                 {136,312,240,112},{80,96,352,352}};
    constexpr double weights[]={.36,.16,.30,.18};
    const double scale=(stride==2 ? .40 : (stride==4 ? .40 : .20));
    for (int k=0;k<4;++k) {
        const Window r=regions[k];
        const int pitch=(r.width+15)/16+2, rows=(r.height+15)/16+2;
        std::vector<Cell> cells(pitch*rows,Cell{});
        for (int y=r.y/stride; y<(r.y+r.height)/stride; ++y) {
            for (int x=r.x/stride; x<(r.x+r.width)/stride; ++x) {
                const float* p=&src[n*y+x];
                const double dx=(p[1]-p[-1])*.5, dy=(p[n]-p[-n])*.5;
                const double u=((x+.5)*stride-r.x)/16.+.5;
                const double v=((y+.5)*stride-r.y)/16.+.5;
                const int a=static_cast<int>(u), b=static_cast<int>(v);
                const double gain=1./std::sqrt(16.+dx*dx+dy*dy);
                const double mass=std::sqrt(dx*dx+dy*dy)*stride*stride/256.;
                const double dir[]={dx,dy,.70710678118*(dx+dy),.70710678118*(dx-dy)};
                for (int j=0;j<2;++j) for (int i=0;i<2;++i) {
                    auto& cell=cells[(b+j)*pitch+a+i];
                    const double t=(i ? u-a : 1.-u+a)*(j ? v-b : 1.-v+b)*mass*gain;
                    for (int z=0;z<4;++z) {
                        const double q=dir[z];
                        cell[2*z+(q<0)] += t*std::abs(q);
                    }
                }
            }
        }
        const double weight=std::sqrt(scale*weights[k]/cells.size());
        for (const auto& cell : cells) {
            double sum=0.;
            for (double h : cell) sum+=h;
            for (double h : cell) features.push_back(weight*std::sqrt(h/(sum+8.)));
            // Separate contrast response, including flat skin and shadows.
            features.push_back(weight*.5*std::log1p(sum/8.));
        }
    }
}

std::vector<double> describe(const std::uint8_t* pixels) {
    auto image=luma(pixels);
    std::vector<double> features;
    for (int stride : {2,4,8}) {
        image=half(image,side*2/stride);
        add_scale(image,stride,features);
    }
    return features;
}
} // namespace

// All buffers are contiguous. bytes must be n * 512 * 512 * 3.
// output has exactly n*n entries. No biometric templates leave this call.
extern "C" __declspec(dllexport) int portrait_contour_distances(
    unsigned n, const std::uint8_t* bgr, std::uint64_t bytes,
    double* output, std::uint64_t count) noexcept {
    constexpr std::uint64_t step=side*side*3;
    if (!n || n>24 || !bgr || !output || bytes!=step*n || count!=n*n) return -1;
    try {
        std::vector<std::vector<double>> vectors;
        for (unsigned i=0;i<n;++i) vectors.push_back(describe(bgr+step*i));
        for (unsigned i=0;i<n;++i) {
            output[i*n+i]=0.;
            for (unsigned j=0;j<i;++j) {
                double total=0.;
                for (std::size_t k=0;k<vectors[i].size();++k) {
                    const double d=vectors[i][k]-vectors[j][k];
                    total+=d*d;
                }
                output[i*n+j]=output[j*n+i]=std::sqrt(total);
            }
        }
        return 0;
    } catch (...) { return -2; }
}
