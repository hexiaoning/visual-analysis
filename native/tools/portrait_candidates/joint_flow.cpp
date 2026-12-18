// Stationary landmark velocities. The returned map samples the unwarped draft once.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int W = 288, H = 320;
struct V {
    double x, y;
    V operator+(V q) const { return {x+q.x, y+q.y}; }
    V operator-(V q) const { return {x-q.x, y-q.y}; }
    V operator*(double s) const { return {x*s, y*s}; }
    double dot(V q) const { return x*q.x+y*q.y; }
};
V sample(const std::vector<V>& f, double x, double y) {
    x = std::clamp(x, 0., W-1.);
    y = std::clamp(y, 0., H-1.);
    int i = std::min(W-2, int(x)), j = std::min(H-2, int(y));
    const V* p = f.data()+j*W+i;
    return (p[0]*(i+1-x)+p[1]*(x-i))*(j+1-y)
         + (p[W]*(i+1-x)+p[W+1]*(x-i))*(y-j);
}
double bell(double x, double y) {
    double q = std::max(0., 1.-x*x-y*y);
    return q*q*(3.-2.*q);
}
double determinant(V a, V b) {
    return (1.+a.x)*(1.+b.y)-a.y*b.x;
}
}

extern "C" __declspec(dllexport) double JointFlow(const double* xy, const double* controls,
                                                float* map) noexcept {
    if (!xy || !controls || !map) return -1.;
    V p[98];
    for (int i=0; i<98; ++i) {
        p[i]={xy[2*i],xy[2*i+1]};
        if (!(std::abs(p[i].x)<=768. && std::abs(p[i].y)<=768.)) return -1.;
    }
    for (int i=0; i<6; ++i) if (!(std::abs(controls[i])<=1.)) return -1.;
    auto center=[&](int start,int n) {
        V c{};
        for (int j=0; j<n; ++j) c=c+p[j+start];
        return c*(1./n);
    };
    const V eyes[]={center(60,8),center(68,8)}, brows[]={center(33,9),center(42,9)};
    V u=eyes[1]-eyes[0];
    double d=std::sqrt(u.dot(u));
    if (!(d>80. && d<180. && u.x>.86*d)) return -1.;
    u=u*(1./d);
    V v={-u.y,u.x};
    V nose=(p[55]+p[59])*.5, mouth=(p[90]+p[94])*.5;
    const double s=d/128., width=(p[82]-p[76]).dot(u)*.5/s;
    if (width<16. || width>110.) return -1.;
    try {
        std::vector<V> f(W*H), next(W*H);
        for (int y=0; y<H; ++y) for (int x=0; x<W; ++x) {
            V r={x+112.,y+112.};
            double a=0., b=0.;
            for (int j=0;j<2;++j) {
                V t=r-eyes[j];
                double h=t.dot(u)/s, k=t.dot(v)/s;
                b+=controls[0]*6.0*std::tanh(k/7.)*bell(h/46., k/28.);
                t=r-brows[j];
                b-=controls[1]*9.*bell(t.dot(u)/(s*59.),t.dot(v)/(s*24.));
            }
            V t=r-nose;
            double h=t.dot(u)/s, k=t.dot(v)/s;
            a+=controls[2]*9.*std::tanh(h/14.)*bell(h/60.,k/37.);
            t=r-mouth;
            h=t.dot(u)/s; k=t.dot(v)/s;
            double w=bell(h/(width+44.),k/55.);
            a+=controls[3]*13.*std::tanh(h/24.)*w;
            b+=(controls[4]*8.*std::tanh(k/10.)+controls[5]*8.*(1.-2.*std::min(1.,h*h/(width*width))))*w;
            double taper=std::clamp((std::min({x,y,W-1-x,H-1-y})-16.)/23.,0.,1.);
            f[y*W+x]=(u*a+v*b)*(-s*taper*taper*(3.-2.*taper)/16.);
        }
        // Four squarings integrate the inverse flow over a unit interval.
        for(int step=0;step<4;++step) {
            for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
                V t=f[y*W+x];
                next[y*W+x]=t+sample(f,x+t.x,y+t.y);
            }
            next.swap(f);
        }
        double minimum=1.;
        for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
            const auto i=y*W+x;
            map[2*i]=float(112.+x+f[i].x);
            map[2*i+1]=float(112.+y+f[i].y);
            if(x+1==W || y+1==H) continue;
            // The bilinear map has affine determinant on every unit cell.
            V a=f[i+1]-f[i], b=f[i+W]-f[i];
            V c=f[i+1+W]-f[i+W], e=f[i+1+W]-f[i+1];
            minimum=std::min({minimum,determinant(a,b),determinant(c,b),
                              determinant(a,e),determinant(c,e)});
        }
        return minimum;
    } catch (...) { return -1.; }
}
