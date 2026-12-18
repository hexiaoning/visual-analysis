// Paired eyewear geometry for aligned faces. Distances are in normalized
// interocular units, using an implicit superellipse for each rim.
#include <algorithm>
#include <cmath>

namespace {
struct V {
    double x, y;
    V operator-(V a) const { return {x-a.x,y-a.y}; }
    V operator+(V a) const { return {x+a.x,y+a.y}; }
    V operator*(double a) const { return {x*a,y*a}; }
    double dot(V a) const { return x*a.x+y*a.y; }
};
double line(double x, double y, double x1, double y1, double x2, double y2) {
    V r{x-x1,y-y1}, d{x2-x1,y2-y1};
    V delta=r-d*std::clamp(r.dot(d)/d.dot(d),0.,1.);
    return std::sqrt(delta.dot(delta));
}
double alpha(double x) {
    double a=std::clamp(x+.5,0.,1.);
    return a*a*(3.-2.*a);
}
}

extern "C" __declspec(dllexport) int optical_planes(const double* eyes,
        const double* lens, float* result) noexcept {
    if(!eyes || !lens || !result) return 1;
    for(int i=0;i<4;++i) if(!(eyes[i]>=60. && eyes[i]<=452.)) return 2;
    V l{eyes[0],eyes[1]}, r{eyes[2],eyes[3]}, center=(l+r)*.5;
    V u=r-l;
    double d=std::sqrt(u.dot(u));
    if(!(d>80. && d<180. && u.x>.86*d)) return 3;
    u=u*(1./d);
    V v{-u.y,u.x};
    double w=lens[0], h=lens[1], dy=lens[2], gap=lens[3], thickness=lens[4];
    if(!(w>=41. && w<=65. && h>=20. && h<=55. && dy>=-12. && dy<=30.
         && gap>=6. && gap<=22. && thickness>=1. && thickness<=8.
         && (lens[5]==2. || lens[5]==4.))) return 4;
    const bool box=lens[5]==4.;
    for(int j=0;j<512;++j) for(int i=0;i<512;++i) {
        V offset=(V{double(i),double(j)}-center)*(128./d);
        double x=std::abs(offset.dot(u)), y=offset.dot(v)-dy;
        float* out=result+3*(512*j+i);
        if(x>180. || std::abs(y)>65.) {
            out[0]=out[1]=out[2]=0.f;
            continue;
        }
        double a=(x-w-gap)/w, b=y/h;
        double m=box ? std::sqrt(std::sqrt(a*a*a*a+b*b*b*b)) : std::sqrt(a*a+b*b);
        double dist=(m-1.)*std::min(w,h);
        double rim=std::abs(dist);
        double bridge=line(x,y,0.,-.31*h,gap+4.,-.18*h);
        double side=line(x,y,gap+2.*w-6.,-.25*h,gap+2.*w+30.,-.48*h);
        double bar=std::min(bridge,side);
        double opacity=std::max(alpha((thickness*.5-rim)*d/128.),
                                alpha((thickness*.49-bar)*d/128.));
        // Three separate layers let a downstream decoder vary the frame,
        // the tint, and the specular line without modifying the input.
        double hi=alpha((.63-std::abs(dist+.30*thickness))*d/128.);
        out[0]=float(opacity);
        out[1]=float(alpha(-dist*d/128.));
        out[2]=float(hi*opacity*std::clamp(.45-y/h,0.,1.));
    }
    return 0;
}