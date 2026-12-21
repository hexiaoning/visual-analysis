#include "observation_window.h"
#include "structure_bank.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace portrait_moments {
namespace {
using namespace cv;
const Rect zones[]={{128,192,128,88},{256,192,128,88},{196,268,120,88},{176,330,160,88}};
Mat luminance(const Mat& x){
    Mat a,y;
    x.convertTo(a,CV_32F);
    cvtColor(a,y,COLOR_BGR2GRAY);
    return y;
}
Mat smooth(const Mat& x,double s){
    Mat y;
    GaussianBlur(x,y,Size(),s);
    return y;
}
Mat band(const Mat& image,double blur){
    Mat y=luminance(image);
    return smooth(y,blur)-smooth(y,std::hypot(blur,14.));
}
// Compare a reblurred draft against the actual observation. Offsets are
// sampled on a coarse grid so fine hallucinated strokes cannot warp independently.
Mat gridFit(const Mat& target,const Mat& source,const Mat& valid){
    Mat field=Mat::zeros(32,32,CV_32FC2);
    // Each cell spans 16 pixels. Only cells in the inner face have
    // a sufficiently wide margin for both the 48 px patch and its search.
    for(int j=10;j<27;++j)for(int i=6;i<26;++i){
        Rect patch(16*i-16,16*j-16,48,48);
        Rect outer(patch.tl()-Point(8,8),Size(64,64));
        if(countNonZero(valid(outer))<outer.area())continue;
        Scalar m,sd;
        meanStdDev(target(patch),m,sd);
        if(sd[0]<2.)continue;
        Mat score;
        matchTemplate(source(outer),target(patch),score,TM_CCOEFF_NORMED);
        double best=0.;
        Point p;
        for(int y=0;y<17;y++)for(int x=0;x<17;x++){
            double v=score.at<float>(y,x)-.00055*((x-8)*(x-8)+(y-8)*(y-8));
            if(v>best){best=v;p=Point(x,y);}
        }
        if(best<.54)continue;
        double gain=std::min(1.,(best-.54)*3.);
        field.at<Vec2f>(j,i)=Vec2f(float((p.x-8)*gain),float((p.y-8)*gain));
    }
    Mat shift;
    resize(smooth(field,.84),shift,source.size(),0,0,INTER_CUBIC);
    return shift;
}
Mat registered(const Mat& rawBand,const Mat& draft,const Mat& valid){
    Mat estimate=band(draft,8.);
    Mat flow=gridFit(rawBand,estimate,valid);
    for(int y=0;y<flow.rows;y++)for(int x=0;x<flow.cols;x++)
        flow.at<Vec2f>(y,x)+=Vec2f(float(x),float(y));
    Mat y;
    remap(draft,y,flow,noArray(),INTER_CUBIC,BORDER_REFLECT_101);
    return y;
}
double match(const Mat& observed,const Mat& predicted){
    Mat a=observed-mean(observed),b=predicted-mean(predicted);
    return a.dot(b)/std::sqrt((a.dot(a)+1.)*(b.dot(b)+1.));
}
SharpView anchor(const Mat& raw,const Mat& picture,int id) {
    SharpView best{};
    double score=-1.;
    // Radius zero tests the unchanged draft. Larger radii retain
    // more of its predicted shading in addition to the fine structure.
    for(int radius:{0,11,8,6,4}){
        SharpView trial{radius?anchorExposure(raw,picture,radius):picture};
        if(!assessStructure(raw,trial)||trial.detail<1.6)continue;
        double q=trial.replay+.014*std::min(5.,trial.detail)+.001*radius;
        if(q>score){score=q;best=trial;}
    }
    best.hypothesis=id;
    return best;
}
// Normalized correlation can give a large response to very faint changes
// in a lens reflection. Also require a visible area of absolute contrast.
bool visibleChange(const Mat& a,const Mat& b,const Mat& valid){
    const Rect regions[]={{144,213,96,53},{272,213,96,53},{213,275,86,67},{187,341,138,62}};
    Mat delta;
    absdiff(smooth(luminance(a),2.),smooth(luminance(b),2.),delta);
    int count=0;
    for(const auto& region:regions){
        if(countNonZero(valid(region))!=region.area())continue;
        if(20*countNonZero(delta(region)>=12.f)>=region.area())++count;
    }
    return count>=2;
}
Mat mix(const Mat& first,const Mat& second,int mask){
    Mat alpha=Mat::zeros(first.size(),CV_32F);
    for(int p=0;p<4;p++)if(mask&(1<<p)){
        const auto& r=zones[p];
        ellipse(alpha,Point(r.x+r.width/2,r.y+r.height/2),Size(r.width/2,43),0,0,360,Scalar(1),FILLED);
    }
    Mat w,a,b,result;
    cvtColor(smooth(alpha,7.),w,COLOR_GRAY2BGR);
    first.convertTo(a,CV_32F);
    second.convertTo(b,CV_32F);
    Mat c=a+w.mul(b-a);
    c.convertTo(result,CV_8U);
    return result;
}
}
std::vector<SharpView> featureAnchors(const cv::Mat& raw,const cv::Mat& primary,const cv::Mat& reflected){
    for(const auto* p:{&raw,&primary,&reflected})
        if(p->type()!=CV_8UC3||p->size()!=Size(512,512))
            throw std::invalid_argument("Expected aligned 512 x 512 BGR images.");
    const auto window=observationWindow(raw);
    const Mat observed=band(raw,3.);
    const Mat a=registered(observed,primary,window.valid);
    const Mat b=registered(observed,reflected,window.valid);
    const Mat x=band(a,8.),y=band(b,8.);
    // Prefer the direct draft on ties. A reflected border must not vote.
    int mask=0;
    for(int p=0;p<4;p++){
        const auto& r=zones[p];
        if(countNonZero(window.valid(r))==r.area() &&
           match(observed(r),y(r))>match(observed(r),x(r))+.002)mask|=1<<p;
    }
    std::vector<SharpView> views;
    auto add=[&](SharpView v){
        if(v.image.empty())return;
        for(const auto& prior:views){
            if(!visibleChange(v.image,prior.image,window.valid) ||
               !differentVisibleContours(v.image,prior.image,window.valid) ||
               !differentShutterViews(v.image,prior.image))return;
        }
        views.push_back(v);
    };
    // The reflected image has already been flipped back into input coordinates.
    auto control=anchor(raw,primary,0);
    auto first=anchor(raw,a,1),second=anchor(raw,b,2);
    auto blended=mask==0?SharpView{}:anchor(raw,mix(a,b,mask),3);
    // Registration alone is not a new appearance. Keep the unwarped face
    // unless both detail and replay support the change.
    if(control.image.empty() || (first.replay>control.replay+.0005 && first.detail>=control.detail))
        add(first);
    else
        add(control);
    add(blended);
    add(second);
    return views;
}

namespace {
// The measured tone can be badly clipped. Use just its middle band to
// constrain contours while retaining the generator's neutral shading.
Mat neutralBand(const Mat& raw) {
    const Mat low=smooth(luminance(raw),3.);
    Scalar mu,sd;
    meanStdDev(low(Rect(134,180,242,219)),mu,sd);
    const double gain=std::clamp(32./std::max(1.,sd[0]),.6,2.);
    return (low-mu[0])*gain;
}
SharpView fitBand(const Mat& raw,const Mat& observed,const Mat& draft,int step) {
    Mat delta=observed-smooth(draft,6.);
    Mat estimate=draft+(.2*step)*(delta-smooth(delta,22.));
    Mat mono8,im;
    estimate.convertTo(mono8,CV_8U);
    cvtColor(mono8,im,COLOR_GRAY2BGR);
    SharpView v{im};
    if(assessStructure(raw,v)&&v.detail>=1.6&&v.replay>=.92)return v;
    return {};
}
// Look for support before adding anything from the input to either
// picture. Both drafts are scored at the same two blur widths.
bool improvesContours(const Mat& raw,const Mat& first,const Mat& second,const Mat& valid) {
    const Mat target=band(raw,3.);
    double gains[4]{};
    for(double width:{5.,9.}){
        const Mat a=band(first,width),b=band(second,width);
        for(int i=0;i<4;i++){
            const Rect& r=zones[i];
            if(countNonZero(valid(r))!=r.area())continue;
            gains[i]+=.5*(match(target(r),b(r))-match(target(r),a(r)));
        }
    }
    double sum=0.;
    int wins=0;
    for(double gain:gains){
        if(gain<-.04)return false;
        if(gain>.005)++wins;
        sum+=gain;
    }
    return wins>=2 && sum>0.;
}
Mat restrictChange(const Mat& base,const Mat& other,const Mat& valid) {
    Mat mask=Mat::zeros(valid.size(),CV_32F);
    // Join the two eyes across the bridge. Leave room for complete
    // eyelids, brows and lip corners rather than bisecting contours.
    ellipse(mask,Point(256,233),Size(145,60),0,0,360,Scalar(1),FILLED);
    ellipse(mask,Point(256,308),Size(62,69),0,0,360,Scalar(1),FILLED);
    ellipse(mask,Point(256,372),Size(107,58),0,0,360,Scalar(1),FILLED);
    mask.setTo(0,valid==0);
    Mat weight=smooth(mask,10.);
    weight.setTo(0,valid==0);
    // Keep the same broad shading and suppress speckle on the cheeks.
    const Mat diff=other-base;
    Mat change=diff-smooth(diff,25.);
    return base+weight.mul(change);
}
}
std::vector<SharpView> residualPortraits(const Mat& raw,const Mat& primary,
                                           const std::function<Mat()>& correct) {
    for(const auto* p:{&raw,&primary})
        if(p->type()!=CV_8UC3||p->size()!=Size(512,512))
            throw std::invalid_argument("Expected aligned 512 x 512 BGR images.");
    const Mat observed=neutralBand(raw),base=luminance(primary);
    for(int step=0;step<=4;step++){
        auto first=fitBand(raw,observed,base,step);
        if(first.image.empty())continue;
        // High replay does not rule out other appearances. Decide on the
        // colour presentation only after testing the alternative.
        auto single=[&]()->std::vector<SharpView>{
            if(step==0 && first.replay>=.96){
                auto color=anchor(raw,primary,2);
                if(!color.image.empty())return {color};
            }
            return {first};
        };
        const Mat corrected=correct();
        if(corrected.type()!=raw.type() || corrected.size()!=raw.size())
            throw std::invalid_argument("Invalid residual draft.");
        const Mat valid=observationWindow(raw).valid;
        if(!improvesContours(raw,primary,corrected,valid))return single();
        // Both views must pass at the same observation strength. Changing
        // the transfer alone must never create a second hypothesis.
        auto v=fitBand(raw,observed,restrictChange(base,luminance(corrected),valid),step);
        if(!v.image.empty() && visibleChange(first.image,v.image,valid) &&
           differentVisibleContours(first.image,v.image,valid) &&
           differentShutterViews(first.image,v.image)){
            v.hypothesis=1;
            return {first,v};
        }
        return single();
    }
    auto fallback=anchor(raw,primary,2);
    if(fallback.image.empty())return {};
    return {fallback};
}
}
