#include "sharp_views.h"
#include "structure_bank.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace portrait_moments {
namespace {
using namespace cv;
#include "aperture_transfer.inc"
// Regress the end-to-end displacement separately from its direction.
// Ridge coefficients from the 56 aligned fitting sequences in lens.py.
double estimateTravel(const Mat& raw,Point2d direction) {
    constexpr double coef[]={-15.458627608804038,31.18528444100255,-10.20109148526685,
        -10.681079983471417,42.39797157557135,-4.221230497629941,
        64.9999561698723,-16.4025086701588,6.615176963335002};
    const double n=norm(direction);
    if (!std::isfinite(n) || n<.001) return 0.;
    const double c=direction.x/n,s=direction.y/n;
    Mat gray;
    cvtColor(raw,gray,COLOR_BGR2GRAY);
    gray.convertTo(gray,CV_32F);
    double z=-20.635481611132217;
    int j=0;
    for (double sigma : {1.7,3.5,7.5}) {
        Mat g;
        GaussianBlur(gray,g,{},sigma);
        Mat gx,gy,energy;
        Sobel(g,gx,CV_32F,1,0,3,.125);
        Sobel(g,gy,CV_32F,0,1,3,.125);
        const Mat a=c*gx+s*gy, b=c*gy-s*gx;
        blur(a.mul(a)+b.mul(b),energy,Size(37,37));
        energy+=.0225;
        Mat logEnergy;
        log(energy,logEnergy);
        const Rect roi(120,162,272,248);
        for (const Mat& feature:std::array<Mat,3>{a.mul(a)/energy,b.mul(b)/energy,logEnergy})
            z+=coef[j++]*mean(feature(roi))[0];
    }
    return std::clamp(z,3.,45.);
}

double sample(const float* table,double r,double u) {
    r=std::clamp(r-.5,0.,13.);u=std::clamp(u-.5,0.,15.);
    int i=std::min(12,int(r)),j=std::min(14,int(u));
    auto interp=[&](int n){return table[n]+(u-j)*(table[n+1]-table[n]);};
    return (i+1-r)*interp(i*16+j)+(r-i)*interp(i*16+j+16);
}
constexpr int extentSide=640;
Mat plane(const Mat& x) {
    Mat f,y;
    x.convertTo(f,CV_32F);
    cvtColor(f,y,COLOR_BGR2GRAY);
    return y;
}
Mat frequency(const Mat& y) {
    Mat pad,out;
    copyMakeBorder(y,pad,64,64,64,64,BORDER_REFLECT_101|BORDER_ISOLATED);
    dft(pad,out,DFT_COMPLEX_OUTPUT);
    return out;
}
Mat project(const Mat& raw,const Mat& anchor,Point2d axis,double extent) {
    Mat y=plane(raw),z=plane(anchor);
    Mat source=frequency(y),base=frequency(z);
    for(int j=0;j<extentSide;++j)for(int i=0;i<extentSide;++i) {
        const double x=(i<extentSide/2?i:i-extentSide)/double(extentSide);
        const double v=(j<extentSide/2?j:j-extentSide)/double(extentSide);
        const double r=std::hypot(x,v)*48.;
        const double u=std::abs(x*axis.x+v*axis.y)*extent*5.;
        const bool nyquist=(i==extentSide/2 || j==extentSide/2);
        const double h=nyquist?1.:sample(transfer[0],r,u);
        const double g=nyquist?1.:sample(transfer[1],r,u);
        const double missing=1.-std::clamp(h/g,0.,1.);
        // Restore phase from the measured frequency where possible.
        // When the learned coherence drops, use the generated prior.
        Vec2f& f=source.at<Vec2f>(j,i);
        f=f*h+base.at<Vec2f>(j,i)*missing;
    }
    Mat restored;
    idft(source,restored,DFT_REAL_OUTPUT|DFT_SCALE);
    const Mat blend=.56*restored(Rect(64,64,512,512))+.44*z;
    Mat delta,result;
    cvtColor(blend-y,delta,COLOR_GRAY2BGR);
    raw.convertTo(result,CV_32F);
    result+=delta;
    result.convertTo(result,CV_8U);
    return result;
}
}

bool refineAperture(const Mat& raw,std::vector<SharpView>& views) {
    if (raw.size()!=Size(512,512) || raw.type()!=CV_8UC3 || views.size()>8)
        throw std::invalid_argument("Invalid aperture inputs.");
    if (views.empty())return false;
    const auto& ref=views.front();
    if (ref.hypothesis!=32 && ref.hypothesis!=33) return false;
    for(const auto& v:views) {
        if (v.image.size()!=raw.size() || v.image.type()!=raw.type())
            throw std::invalid_argument("Invalid aperture anchor.");
        if(v.hypothesis==63)return false;
    }
    const Point2d direction=shutterAxis(raw);
    const double length=estimateTravel(raw,direction);
    if (!(length>0.))return false;
    SharpView trial{project(raw,ref.image,direction*(1./norm(direction)),length)};
    if(!assessStructure(raw,trial) || trial.detail<std::max(1.60,.85*ref.detail) ||
       trial.replay<ref.replay || differentAppearance(trial.image,ref.image))return false;
    for (size_t i=1;i<views.size();++i)
        if (!differentAppearance(trial.image,views[i].image))return false;
    trial.hypothesis=63;
    views.front()=trial;
    return true;
}
}
