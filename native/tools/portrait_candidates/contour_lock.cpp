// Map a decoded face back to measured lip and eyelid contours. Each local
// inverse map is fitted to a separate set of knots. Scale displacement on
// each chart before composing, never repeatedly resample a face.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
constexpr int W=288, H=320, N=20;
struct Point {
    double x{}, y{};
    Point operator+(Point b) const { return {x+b.x,y+b.y}; }
    Point operator-(Point b) const { return {x-b.x,y-b.y}; }
    Point operator*(double v) const { return {x*v,y*v}; }
    double dot(Point b) const { return x*b.x+y*b.y; }
    double length() const { return std::sqrt(dot(*this)); }
};
double phi(Point d, double radius) {
    const double t=d.dot(d)/(radius*radius);
    if (t>=1.) return 0.;
    const double r=std::sqrt(t), a=1.-r;
    return a*a*a*a*(1.+4.*r);
}
double norm(Point a, Point b) {
    const double aa=a.dot(a), bb=b.dot(b), ab=a.dot(b);
    return std::sqrt(.5*(aa+bb+std::sqrt((aa-bb)*(aa-bb)+4.*ab*ab)));
}
// The Jacobian of a bilinear vector field is affine in cell coordinates.
// Convexity of the operator norm reduces its maximum to four corners.
double strain(const std::vector<Point>& field) {
    double peak=0.;
    for (int y=0;y<H-1;++y) for (int x=0;x<W-1;++x) {
        const Point* p=field.data()+y*W+x;
        const Point a=p[1]-p[0], b=p[W]-p[0], c=p[W+1]-p[W], d=p[W+1]-p[1];
        if (a.dot(a)+b.dot(b)+c.dot(c)+d.dot(d)==0.) continue;
        peak=std::max({peak,norm(a,b),norm(a,d),norm(c,b),norm(c,d)});
    }
    return peak;
}
double factor(double bound, double peak) {
    return peak>bound ? bound/peak : 1.;
}

void add(std::vector<Point>& output, const double* target, const double* source,
         int count, double radius, double amount, double budget, double* log) {
    std::array<Point,N> knots{}, weights{};
    double lower[N][N]{};
    for (int i=0;i<count;++i) {
        knots[i]={target[2*i],target[2*i+1]};
        const Point p{source[2*i],source[2*i+1]};
        weights[i]=(p-knots[i])*amount;
        for (int j=0;j<=i;++j) {
            // The ridge handles coincident inner lip points on shut mouths.
            double v=phi(knots[i]-knots[j],radius)+(i==j?.075:0.);
            for (int k=0;k<j;++k) v-=lower[i][k]*lower[j][k];
            lower[i][j]=(i==j)?std::sqrt(v):v/lower[j][j];
        }
        for (int j=0;j<i;++j) weights[i]=weights[i]-weights[j]*lower[i][j];
        weights[i]=weights[i]*(1./lower[i][i]);
    }
    for (int i=count-1;i>=0;--i) {
        for (int j=i+1;j<count;++j) weights[i]=weights[i]-weights[j]*lower[j][i];
        weights[i]=weights[i]*(1./lower[i][i]);
    }
    std::vector<Point> local(W*H);
    for (int i=0;i<count;++i) {
        const int cx=int(knots[i].x)-112, cy=int(knots[i].y)-112, r=int(radius)+1;
        for (int y=std::max(0,cy-r);y<=std::min(H-1,cy+r);++y)
            for (int x=std::max(0,cx-r);x<=std::min(W-1,cx+r);++x) {
                const Point pos{112.+x,112.+y};
                auto& v=local[y*W+x];
                v=v+weights[i]*phi(pos-knots[i],radius);
            }
    }
    double extent=0.;
    for (int y=0;y<H;++y) for (int x=0;x<W;++x) {
        const double t=std::clamp((std::min({x,y,W-1-x,H-1-y})-9.)/18.,0.,1.);
        auto& v=local[y*W+x];
        v=v*(t*t*(3.-2.*t));
        extent=std::max(extent,v.length());
    }
    const double peak=strain(local), gain=std::min(factor(budget,peak),factor(6.,extent));
    log[0]=peak; log[1]=extent; log[2]=gain;
    for (int i=0;i<W*H;++i) output[i]=output[i]+local[i]*gain;
}
}

extern "C" __declspec(dllexport) int contour_lock(
    const double* target, const double* decoded, double eyes, double mouth,
    float* map, double* report) noexcept {
    if (!target || !decoded || !map || !report ||
        !(eyes>=0. && eyes<=1.6) || !(mouth>=0. && mouth<=1.6)) return -1;
    for (int i=0;i<196;++i) {
        if (!(std::abs(target[i])<=1024.) || !(std::abs(decoded[i])<=1024.)) return -1;
    }
    try {
        std::vector<Point> field(W*H);
        add(field,target+120,decoded+120,8,31.,eyes,.20,report);
        add(field,target+136,decoded+136,8,31.,eyes,.20,report+3);
        add(field,target+152,decoded+152,20,43.,mouth,.27,report+6);
        double peak=strain(field), extent=0.;
        for (const auto& v:field) extent=std::max(extent,v.length());
        const double gain=std::min(factor(.27,peak),factor(6.,extent));
        report[9]=peak; report[10]=extent; report[11]=gain;
        for (int i=0;i<W*H;++i) {
            Point p=field[i]*gain;
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) return -2;
            map[2*i]=float(i%W+112.+p.x);
            map[2*i+1]=float(i/W+112.+p.y);
        }
        return 0;
    } catch (...) { return -2; }
}
