// Partial eyelid occlusion for an aligned 512px portrait. Preserve the
// visible aperture exactly and conserve every 16x16 BGR block sum.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {
using Byte = std::uint8_t;
constexpr int W = 512, N = W*W;
constexpr int cell = 16;
struct Point {
    double x, y;
    Point operator-(Point q) const { return {x-q.x,y-q.y}; }
    double dot(Point q) const { return x*q.x+y*q.y; }
};

double smooth(double t) {
    t = std::clamp(t,0.,1.);
    return t*t*(3.-2.*t);
}
struct Curve {
    Point p[5];
    bool valid() const {
        for (int i=1;i<5;++i)
            if (p[i].x-p[i-1].x < .25 || std::abs(p[i].y)>32.) return false;
        return true;
    }
    double height(double a) const {
        int i = 0;
        while (i < 3 && a > p[i+1].x) ++i;
        const Point d=p[i+1]-p[i];
        return p[i].y+d.y*std::clamp((a-p[i].x)/d.x,0.,1.);
    }
};
double sample(const Byte* src,double x,double y,int c) {
    x=std::clamp(x,0.,510.999999);
    y=std::clamp(y,0.,510.999999);
    int i=static_cast<int>(x), j=static_cast<int>(y);
    const Byte* s=src+3*(j*W+i)+c;
    return std::lerp(std::lerp(s[0],s[3],x-i),
                     std::lerp(s[3*W],s[3*W+3],x-i),y-j);
}

bool draw(const Byte* src, const double* eye, double amount, double bias,
          Byte* dst, Byte* mask, std::array<float,N>& mobility) {
    Point p[8];
    for (int i=0;i<8;++i) {
        p[i]={eye[2*i],eye[2*i+1]};
        if (!(p[i].x>=48 && p[i].x<=463 && p[i].y>=48 && p[i].y<=463)) return false;
    }
    const auto axis=p[4]-p[0];
    const double length=std::hypot(axis.x,axis.y);
    if (length<20 || length>100 || axis.x<.65*length) return false;
    const Point u{axis.x/length,axis.y/length}, v{-u.y,u.x};
    Curve top{},bottom{};
    for (int i=0;i<5;++i) {
        const Point a=p[i]-p[0], b=p[(8-i)%8]-p[0];
        top.p[i]={a.dot(u),a.dot(v)};
        bottom.p[i]={b.dot(u),b.dot(v)};
    }
    if (!top.valid() || !bottom.valid()) return false;
    const int cx=static_cast<int>((p[0].x+p[4].x)*.5);
    const int cy=static_cast<int>((p[0].y+p[4].y)*.5);
    for (int y=std::max(0,cy-88);y<=std::min(W-1,cy+88);++y)
    for (int x=std::max(0,cx-88);x<=std::min(W-1,cx+88);++x) {
        const Point delta{x-p[0].x,y-p[0].y};
        const double a=delta.dot(u), b=delta.dot(v);
        if (a<0. || a>length) continue;
        const double t=top.height(a), h=bottom.height(a);
        if (h<t-.5) return false;
        const double extent=std::max(0.,h-t);
        const double closing=amount*std::max(0.,extent-2.);
        const double upper=t+bias*closing, lower=h-(1.-bias)*closing;
        const int idx=y*W+x;
        // A ray inside the residual aperture remains at its original location.
        if (b>=upper && b<=lower) {
            if (mask[idx]) return false;
            mask[idx]=1;
            continue;
        }
        const double distance=std::max(upper-b,b-lower);
        if (distance>=26. || closing<=0.) continue;
        if (mask[idx]) return false;
        // Skin samples move with the rim. The two sides meet the unchanged
        // eyeball at a depth discontinuity, never by shrinking its texture.
        const double shift=(b<upper ? -bias : 1.-bias)*closing;
        const double motion=shift*smooth(1.-distance/26.);
        const double opacity=smooth(distance/1.25);
        mask[idx]=2;
        mobility[idx]=static_cast<float>((.14+.86*smooth(distance/6.))*smooth((26.-distance)/9.));
        for (int c=0;c<3;++c) {
            const int k=3*idx+c;
            dst[k]=static_cast<Byte>(std::lround(std::lerp(
                double(src[k]),sample(src,x+motion*v.x,y+motion*v.y,c),opacity)));
        }
    }
    return true;
}

// Project on the parent's exact sum with a pinned aperture. Saturated
// channels are handled by the clipped monotone solve. Fractional corrections
// are rounded jointly rather than rounding each pixel independently.
void balance(const Byte* src,Byte* dst,const int* pixels,int n,
             const std::array<float,N>& mobility,int c) {
    int change=0;
    for (int i=0;i<n;++i) {
        int j=3*pixels[i]+c;
        change+=int(src[j])-dst[j];
    }
    if (!change) return;
    const int sign=change>0?1:-1, need=std::abs(change);
    auto step=[&](int idx,double multiplier) {
        int value=dst[3*idx+c];
        return std::min(double(sign>0?255-value:value),
                        multiplier*std::max(.01,double(mobility[idx])));
    };
    double lo=0.,hi=25501.;
    for (int round=0;round<34;++round) {
        double m=(lo+hi)*.5, sum=0.;
        for (int i=0;i<n;++i) sum+=step(pixels[i],m);
        if (sum<need) lo=m; else hi=m;
    }
    int total=0;
    double acc=0.;
    for (int i=0;i<n;++i) {
        const int idx=pixels[i],j=3*idx+c;
        acc+=step(idx,hi);
        const int target=static_cast<int>(std::lround(acc));
        dst[j]=static_cast<Byte>(std::clamp(int(dst[j])+sign*(target-total),0,255));
        total=target;
    }
}

// Diffuse the photometric residual before integer rounding. Independent
// block offsets produce seams, especially where the aperture cuts a cell.
void smoothBalance(const Byte* src,Byte* dst,Byte* mask,float* weight) {
    constexpr int pitch=W/cell;
    struct Tile {int x,y; double inv;};
    std::array<Tile,pitch*pitch> tiles;
    int count=0;
    for (int by=0;by<W;by+=cell) for (int bx=0;bx<W;bx+=cell) {
        bool active=false;
        for (int y=by;y<by+cell&&!active;++y) for (int x=bx;x<bx+cell;++x)
            if (mask[y*W+x]==2) {active=true;break;}
        if (!active) continue;
        double sum=0.;
        for (int y=by;y<by+cell;++y) for (int x=bx;x<bx+cell;++x) {
            const int i=y*W+x;
            if (mask[i]==1) continue;
            // Keep at least half the photometric capacity of a skin pixel.
            weight[i]=.5f+.5f*weight[i];
            mask[i]=2;
            sum+=weight[i];
        }
        if (sum>0.) tiles[count++]={bx,by,.9/sum};
    }
    auto field=std::make_unique<std::array<double,N>>();
    for (int c=0;c<3;++c) {
        std::array<double,pitch*pitch> control{};
        for (int iter=0;iter<32;++iter) {
            double worst=0.;
            for (int k=0;k<count;++k) {
                auto [bx,by,inv]=tiles[k];
                double err=0.;
                for (int y=by;y<by+cell;++y) for (int x=bx;x<bx+cell;++x) {
                    const int i=y*W+x;
                    if (mask[i]!=2) continue;
                    const int j=i*3+c;
                    err+=src[j]-std::clamp(dst[j]+weight[i]*(*field)[i],0.,255.);
                }
                worst=std::max(worst,std::abs(err));
                control[by/cell*pitch+bx/cell]=err*inv;
            }
            if (worst<.5) break;
            for (int k=0;k<count;++k) {
                auto [bx,by,inv]=tiles[k];
                (void)inv;
                for (int y=by;y<by+cell;++y) for (int x=bx;x<bx+cell;++x) {
                    const int i=y*W+x;
                    if (mask[i]!=2) continue;
                    const int a=(x+cell/2)/cell-1,b=(y+cell/2)/cell-1;
                    const double u=(x+.5)/cell-.5-a,v=(y+.5)/cell-.5-b;
                    auto get=[&](int dx,int dy) {
                        return control[std::clamp(b+dy,0,pitch-1)*pitch+std::clamp(a+dx,0,pitch-1)];
                    };
                    (*field)[i]+=std::lerp(std::lerp(get(0,0),get(1,0),u),
                                           std::lerp(get(0,1),get(1,1),u),v);
                }
            }
        }
        for (int k=0;k<count;++k) {
            const auto tile=tiles[k];
            for (int y=tile.y;y<tile.y+cell;++y) for (int x=tile.x;x<tile.x+cell;++x) {
                const int i=y*W+x,j=i*3+c;
                if (mask[i]!=2) continue;
                dst[j]=static_cast<Byte>(std::lround(std::clamp(dst[j]+weight[i]*(*field)[i],0.,255.)));
                (*field)[i]=0.;
            }
        }
    }
}
} // namespace

extern "C" __declspec(dllexport) int portrait_partial_aperture(
    const Byte* src, std::uint64_t bytes, const double* eyes, std::uint64_t coords,
    double amount, double bias, Byte* dst, std::uint64_t outputBytes,
    Byte* mask, std::uint64_t maskBytes) noexcept {
    if (!src || !eyes || !dst || !mask || src==dst || src==mask || dst==mask ||
        bytes!=3*N || coords!=32 || outputBytes!=3*N || maskBytes!=N ||
        !(amount>=0. && amount<=.85 && bias>=.15 && bias<=.85)) return 1;
    try {
        std::memcpy(dst,src,3*N);
        std::memset(mask,0,N);
        auto weights=std::make_unique<std::array<float,N>>();
        for (int eye=0;eye<2;++eye)
            if (!draw(src,eyes+16*eye,amount,bias,dst,mask,*weights)) return 2;
        smoothBalance(src,dst,mask,weights->data());
        for (int by=0;by<W;by+=cell) for (int bx=0;bx<W;bx+=cell) {
            int pixels[cell*cell],n=0;
            for (int y=by;y<by+cell;++y) for (int x=bx;x<bx+cell;++x) {
                const int idx=y*W+x;
                if (mask[idx]==2) pixels[n++]=idx;
            }
            for (int c=0;c<3 && n;++c) {
                balance(src,dst,pixels,n,*weights,c);
                int diff=0;
                for (int i=0;i<n;++i) diff+=int(src[3*pixels[i]+c])-dst[3*pixels[i]+c];
                if (diff) return 3;
            }
        }
        return 0;
    } catch (...) { return 4; }
}
