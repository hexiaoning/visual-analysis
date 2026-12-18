// Invert a continuous bilinear displacement with fixed boundaries.
// The corner bound applies to the whole cell by convexity of the matrix norm.
#include <algorithm>
#include <cmath>

namespace {
constexpr int W=33, H=37, Step=8, Margin=128;
struct Vec {
    double x, y;
    Vec operator-(Vec p) const { return {x-p.x,y-p.y}; }
    Vec operator+(Vec p) const { return {x+p.x,y+p.y}; }
    Vec operator*(double a) const { return {x*a,y*a}; }
    double dot(Vec p) const { return x*p.x+y*p.y; }
    double len() const { return std::sqrt(dot(*this)); }
};
double norm(Vec a, Vec b) {
    double x=a.dot(a), y=b.dot(b), z=a.dot(b);
    return std::sqrt((x+y+std::hypot(x-y,2*z))*.5)/Step;
}
Vec sample(const Vec* f, Vec p) {
    const double x=(p.x-Margin)/Step, y=(p.y-Margin)/Step;
    if (x<=0 || y<=0 || x>=W-1 || y>=H-1) return {};
    const int a=int(x), b=int(y);
    f+=b*W+a;
    return (f[0]*(a+1-x)+f[1]*(x-a))*(b+1-y)
        +(f[W]*(a+1-x)+f[W+1]*(x-a))*(y-b);
}
}

extern "C" __declspec(dllexport)
int InvertProfile(const double* data, double limit, float* map, double* report) noexcept {
    if (!data || !map || !report || !(limit>0 && limit<=.5)) return 1;
    Vec f[W*H];
    double peak=0, slope=0, residual=0;
    for (int k=0;k<W*H;++k) {
        f[k]={data[2*k],data[2*k+1]};
        double d=f[k].len();
        if (!(d<=512.)) return 2;
        if ((k%W==0 || k%W==W-1 || k<W || k>=(H-1)*W) && d!=0.) return 3;
        peak=std::max(peak,d);
    }
    for (int j=0;j<H-1;++j) for (int i=0;i<W-1;++i) {
        const Vec* v=f+j*W+i;
        Vec a=v[1]-v[0], b=v[W]-v[0], c=v[W+1]-v[W], d=v[W+1]-v[1];
        slope=std::max({slope,norm(a,b),norm(a,d),norm(c,b),norm(c,d)});
    }
    double gain=std::min({1.,limit/std::max(slope,1.e-12),11./std::max(peak,1.e-12)});
    for (Vec& p:f) p=p*gain;
    for (int y=112;y<432;++y) for (int x=112;x<400;++x) {
        const Vec goal={double(x),double(y)};
        Vec p=goal;
        for (int k=0;k<22;++k) {
            Vec q=goal-sample(f,p);
            auto diff=p-q;
            p=q;
            if (diff.dot(diff)<1.e-12) break;
        }
        map[0]=float(p.x);
        map[1]=float(p.y);
        const Vec rounded={map[0],map[1]};
        residual=std::max(residual,(rounded+sample(f,rounded)-goal).len());
        map+=2;
    }
    report[0]=gain;
    report[1]=gain*peak;
    report[2]=gain*slope;
    report[3]=residual;
    return residual<=.0001 ? 0 : 4;
}
