// Sampling grids for reversible changes of facial proportions.
// v is distance below the center. Width can vary between eyes and lips.
#include <algorithm>
#include <cmath>

namespace {
constexpr int side = 512;
struct Section {
    double width, slope, height, bow, shear, turn;
    double vertical(double v) const noexcept {
        return height*v+bow*std::tanh(v/65.);
    }
    double inverse(double z) const noexcept {
        double v=z/height;
        for(int j=0;j<5;++j) {
            double t=std::tanh(v/65.);
            v-=(height*v+bow*t-z)/(height+bow*(1.-t*t)/65.);
        }
        return v;
    }
    double across(double v) const noexcept {
        return width+slope*std::tanh(v/54.);
    }
};
}

// forward samples a decoded result in original coordinates. backward is
// the inverse pull map, used to present the guide to the neural decoder.
extern "C" __declspec(dllexport) int section_maps(const double* parameters,
        float* forward, float* backward, float* confidence) noexcept {
    if(!parameters || !forward || !backward || !confidence || forward==backward) return 1;
    const auto* p=parameters;
    Section s{p[0],p[1],p[2],p[3],p[4],p[5]};
    if(!(s.width>=.80 && s.width<=1.20 && std::abs(s.slope)<=.15 &&
         s.height>=.82 && s.height<=1.18 && std::abs(s.bow)<=12. &&
         std::abs(s.shear)<=.12 && std::abs(s.turn)<=.18)) return 2;
    constexpr double cx=255.5, cy=286.;
    const double c=std::cos(s.turn), r=std::sin(s.turn);
    for(int y=0;y<side;++y) {
        double v=y-cy, h=s.vertical(v), scale=s.across(v);
        for(int x=0;x<side;++x) {
            const int i=side*y+x;
            double u=x-cx;
            double a=scale*u+s.shear*v;
            double fx=cx+c*a-r*h, fy=cy+r*a+c*h;
            forward[2*i]=float(fx);
            forward[2*i+1]=float(fy);
            double z=-r*u+c*v;
            double iv=s.inverse(z);
            double iu=(c*u+r*v-s.shear*iv)/s.across(iv);
            backward[2*i]=float(iu+cx);
            backward[2*i+1]=float(iv+cy);
            // Never use reflected padding as evidence in the output.
            double edge=std::min({fx,fy,511.-fx,511.-fy,
                                  double(x),double(y),511.-x,511.-y});
            double t=std::clamp((edge-20.)/48.,0.,1.);
            confidence[i]=float(t*t*(3.-2.*t));
        }
    }
    return 0;
}
