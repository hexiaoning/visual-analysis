#include "sharp_views.h"
#include "structure_bank.h"
#include "observation_window.h"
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

namespace {
// Build a pair of filters with the calibrated magnitude and opposite
// phase. Split the real cepstrum across the measured motion axis.
std::vector<Mat> factors(const Mat& raw) {
    const Point2d direction=shutterAxis(raw);
    const double length=estimateTravel(raw,direction);
    if (!(length>0.))return {};
    const Point2d axis=direction*(1./norm(direction));
    Mat y=plane(raw),f=frequency(y),gain(f.size(),CV_32F);
    auto signedIndex=[](int i){return i<extentSide/2?i:i-extentSide;};
    for(int j=0;j<f.rows;++j)for(int i=0;i<f.cols;++i) {
        const double x=signedIndex(i)/double(extentSide),v=signedIndex(j)/double(extentSide);
        const double u=std::abs(x*axis.x+v*axis.y)*length*5.;
        gain.at<float>(j,i)=(i==extentSide/2 || j==extentSide/2)?1.f:
            float(sample(transfer[1],std::hypot(x,v)*48.,u));
    }
    Mat logGain,cep,phase;
    log(gain,logGain);
    // logGain is real and even. Its scaled forward transform is the real cepstrum.
    dft(logGain,cep,DFT_COMPLEX_OUTPUT|DFT_SCALE);
    for(int j=0;j<f.rows;++j)for(int i=0;i<f.cols;++i) {
        const double u=signedIndex(i)*axis.x+signedIndex(j)*axis.y;
        auto& p=cep.at<Vec2f>(j,i);
        p=Vec2f((j==extentSide/2 || i==extentSide/2)?0.f:float(p[0]*std::tanh(u)),0.f);
    }
    dft(cep,phase,DFT_COMPLEX_OUTPUT);
    std::vector<Mat> result;
    for(double sign:{1.,-1.}) {
        Mat h=f.clone();
        for(int j=0;j<f.rows;++j)for(int i=0;i<f.cols;++i) {
            double theta=phase.at<Vec2f>(j,i)[1]*sign;
            auto& p=h.at<Vec2f>(j,i);
            p=(std::cos(theta)*p+std::sin(theta)*Vec2f(-p[1],p[0]))*gain.at<float>(j,i);
        }
        Mat z,delta,v;
        idft(h,z,DFT_REAL_OUTPUT|DFT_SCALE);
        cvtColor(z(Rect(64,64,512,512))-y,delta,COLOR_GRAY2BGR);
        raw.convertTo(v,CV_32F);
        v+=delta;
        v.convertTo(v,CV_8U);
        result.push_back(v);
    }
    return result;
}
}

bool refineAsymmetric(const Mat& raw,const ObservationWindow& window,std::vector<SharpView>& views) {
    // Only consider an uncalibrated leading render. Never change a
    // member of a trajectory whose *joint* exposure was measured.
    if (views.empty())return false;
    const auto& anchor=views.front();
    if (anchor.hypothesis!=32 && anchor.hypothesis!=33)return false;
    if (raw.size()!=Size(512,512) || raw.type()!=CV_8UC3 ||
        window.valid.type()!=CV_8U || window.valid.size()!=raw.size() || views.size()>8)
        throw std::invalid_argument("Invalid asymmetric projection inputs.");
    std::vector<Mat> shown;
    auto visible=[&](const Mat& image) {
        Mat p=image.clone();
        raw.copyTo(p,window.valid==0);
        return p;
    };
    for(const auto& v:views) {
        if (v.image.size()!=raw.size() || v.image.type()!=raw.type())
            throw std::invalid_argument("Invalid projection anchor.");
        if (v.hypothesis==58 || v.hypothesis==59)return false;
        shown.push_back(visible(v.image));
    }
    SharpView best=anchor;
    int phase=58;
    for(const Mat& guide:factors(raw)) {
        SharpView v{transferSupportedDetail(guide,anchor.image)};
        v.hypothesis=phase++;
        // Blurring away an edge can improve replay. Use it as a gate
        // against the incoming image, then prefer stronger detail.
        if (!assessStructure(raw,v) || v.detail<std::max(1.60,.85*anchor.detail) ||
            v.replay<=anchor.replay ||
            (best.hypothesis!=anchor.hypothesis && v.detail<=best.detail))continue;
        Mat proposal=visible(v.image);
        if (differentVisibleContours(proposal,shown.front(),window.valid))continue;
        if (!std::all_of(shown.begin()+1,shown.end(),[&](const Mat& other){
                return differentVisibleContours(proposal,other,window.valid);
            }))continue;
        best=v;
    }
    if (best.hypothesis==anchor.hypothesis)return false;
    views.front()=best;
    return true;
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
