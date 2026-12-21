#include "observation_window.h"
#include <array>
#include <stdexcept>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace portrait_moments {
namespace {
using namespace cv;
using namespace cv;
// Use only pixels with sufficient support for both the smoothing kernel
// and the search. A hidden border must not introduce a matching edge.
struct Features {
    Mat band,dx,dy,weight;
    Features(const Mat& p,const Mat& valid) {
        Mat y,g,low;
        cvtColor(p,y,COLOR_BGR2GRAY);
        y.convertTo(y,CV_32F);
        GaussianBlur(y,g,{},1.75);
        GaussianBlur(y,low,{},5.);
        band=g-low;
        Sobel(g,dx,CV_32F,1,0,3,.125);
        Sobel(g,dy,CV_32F,0,1,3,.125);
        erode(valid,weight,getStructuringElement(MORPH_RECT,Size(41,41)));
    }
};
struct Region {
    double line=0., edge=0., energy=0.;
    Point offset;
};
Region region(const Features& a,const Features& b,Rect area) {
    constexpr int limit=24;
    const Rect search=area+Size(limit*2,limit*2)-Point(limit,limit);
    Mat response;
    matchTemplate(b.band(search),a.band(area),response,TM_CCOEFF_NORMED);
    Point location;
    minMaxLoc(response,nullptr,nullptr,nullptr,&location);
    const Point offset=location-Point(limit,limit);
    const Rect other=area+offset;
    if (countNonZero(a.weight(area))!=area.area() ||
        countNonZero(b.weight(other))!=area.area()) return {};
    const double aa=a.dx(area).dot(a.dx(area))+a.dy(area).dot(a.dy(area));
    const double bb=b.dx(other).dot(b.dx(other))+b.dy(other).dot(b.dy(other));
    const double ab=a.dx(area).dot(b.dx(other))+a.dy(area).dot(b.dy(other));
    const double power=std::sqrt(std::min(aa,bb)/area.area());
    const double edge=1.-ab/std::max(1.e-8,std::sqrt(aa*bb));
    return {1.-response.at<float>(location),edge,power,offset};
}
bool confirmedContours(const Mat& first,const Mat& second,const Mat& valid) {
    const Features a(first,valid),b(second,valid);
    const Rect boxes[]={{144,213,96,53},{272,213,96,53},{213,275,86,67},{187,341,138,62}};
    int changed=0;
    double strongest=0.;
    for(auto box:boxes) {
        const Region f=region(a,b,box),r=region(b,a,box);
        // Inconsistent registration or low energy is not evidence.
        if (norm(f.offset+r.offset)>5. || std::min(f.energy,r.energy)<.85)continue;
        const double gap=std::min({f.line,r.line,f.edge,r.edge});
        if (gap>=.10)++changed;
        strongest=std::max(strongest,gap);
    }
    return changed>=2 && strongest>=.15;
}

struct Boundary {
    double angle=0.,offset=0.,error=1e9;
    Point2d normal()const{return {std::cos(angle*CV_PI/180.),std::sin(angle*CV_PI/180.)};}
};
// Search the symmetry line of the padding. Do not compare across face
// photographs or use the warp that was used to make the image.
double symmetry(const Mat& y,Boundary edge,int stage) {
    const Point2d n=edge.normal(),t(-n.y,n.x);
    const Point2d center(255.5,255.5),c=center+n*edge.offset;
    auto valid=[](Point2d p){return p.x>=0 && p.y>=0 && p.x<511. && p.y<511.;};
    auto sample=[&](Point2d p)->double{
        int x=int(p.x),j=int(p.y);
        const float* a=y.ptr<float>(j)+x;
        const float* b=y.ptr<float>(j+1)+x;
        double u=p.x-x,v=p.y-j;
        return (1.-v)*(a[0]+u*(a[1]-a[0]))+v*(b[0]+u*(b[1]-b[0]));
    };
    double error=0.,energy=0.;
    int count=0;
    const int stride=stage==0?23:stage==1?13:6;
    const int limit=stage<2?42:182;
    for (int j=-350;j<350;j+=stride){
        const Point2d p=c+t*j;
        if(!valid(p))continue;
        for (int k=7;k<limit;k+=stage<2?15:11){
            const Point2d a=p+n*k,b=p-n*k,da=p+n*(k-5),db=p-n*(k-5);
            if(!valid(a)||!valid(b)) break;
            const double f=sample(a),g=sample(b),df=sample(da),dg=sample(db);
            const double x=f-g,w=std::abs(f-df)+std::abs(g-dg);
            const double s=std::min(w,18.);
            error+=std::min(20.,std::abs(x));
            energy+=s;
            ++count;
        }
    }
    if (count<(stage==0?11:stage==1?18:34) || energy<count*.52) return 1.e9;
    return error/(.5*energy+.5*count);
}
std::vector<Boundary> reflectors(const Mat& raw) {
    if(raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected a single registered BGR crop.");
    Mat y;
    cvtColor(raw,y,COLOR_BGR2GRAY);
    y.convertTo(y,CV_32F);
    GaussianBlur(y,y,{},1.25);
    std::array<Boundary,36> coarse;
    for(int a=0;a<360;++a)for(int r=0;r<=328;r+=2) {
        Boundary b{double(a),double(r)};
        b.error=symmetry(y,b,0);
        if (b.error<coarse[a/10].error) coarse[a/10]=b;
    }
    std::vector<Boundary> kept;
    for (auto b:coarse) {
        if(b.error>.98)continue;
        for(double step:{.5,.125,.03125}) {
            Boundary best=b;
            best.error=1e9;
            for(int da=-4;da<=4;++da)for(int dr=-4;dr<=4;++dr) {
                Boundary next{b.angle+step*da,b.offset+step*dr};
                next.error=symmetry(y,next,1);
                if (next.error<best.error)best=next;
            }
            b=best;
        }
        b.error=symmetry(y,b,2);
        if(b.error<.17)kept.push_back(b);
    }
    std::sort(kept.begin(),kept.end(),[](auto a,auto b){return a.error<b.error;});
    std::vector<Boundary> result;
    for(auto b:kept) {
        const auto n=b.normal();
        if (std::all_of(result.begin(),result.end(),[&](auto other){
            return std::abs(n.dot(other.normal()))<.012;
        }))result.push_back(b);
    }
    return result;
}
Mat evidence(const std::vector<Boundary>& lines) {
    Mat mask(512,512,CV_8U,Scalar(255));
    for(auto edge:lines){
        // The larger side need not be the real side when the crop
        // extends far outside the photograph. Do not guess at the center.
        if(edge.offset<64.)continue;
        const auto n=edge.normal();
        for(int y=0;y<512;++y)for(int x=0;x<512;++x)
            if(n.dot(Point2d(x-255.5,y-255.5))>edge.offset+1.)mask.at<uchar>(y,x)=0;
    }
    return mask;
}
}

ObservationWindow observationWindow(const Mat& raw) {
    const auto lines=reflectors(raw);
    ObservationWindow window;
    window.valid=evidence(lines);
    for (auto edge:lines) {
        if(edge.offset<64.) ++window.uncertain;
        else ++window.detected;
    }
    return window;
}

Mat ObservationWindow::render(const Mat& image) const {
    if (image.type()!=CV_8UC3 || image.size()!=Size(512,512) ||
        valid.size()!=image.size() || valid.type()!=CV_8U)
        throw std::invalid_argument("Expected a registered crop and validity map.");
    Mat rgba;
    cvtColor(image,rgba,COLOR_BGR2BGRA);
    insertChannel(valid,rgba,3);
    return rgba;
}

bool differentVisibleContours(const Mat& a,const Mat& b,const Mat& valid) {
    if (valid.type()!=CV_8U || valid.size()!=Size(512,512) ||
        a.type()!=CV_8UC3 || b.type()!=CV_8UC3 || a.size()!=valid.size() || b.size()!=valid.size())
        throw std::invalid_argument("Expected two aligned images and a crop mask.");
    if (!confirmedContours(a,b,valid))return false;
    const auto gaps=localAppearanceResiduals(a,b);
    return std::count_if(gaps.begin(),gaps.end(),[](double d){return d>=.10;})>=2;
}

void removeReflectedDuplicates(const Mat& raw,const ObservationWindow& window,
                               std::vector<SharpView>& views) {
    if (window.detected==0 || views.size()<2) return;
    // Give the excluded area identical pixels in all comparisons.
    // A second reflected face alone cannot justify a second result.
    Mat hidden=window.valid==0;
    std::vector<Mat> compared;
    std::vector<SharpView> retained;
    for (const auto& v:views) {
        Mat visible=v.image.clone();
        raw.copyTo(visible,hidden);
        if (!std::all_of(compared.begin(),compared.end(),[&](const Mat& prev){
            return differentAppearance(visible,prev) ||
                (differentShutterViews(visible,prev) && confirmedContours(visible,prev,window.valid));
        })) continue;
        compared.push_back(visible);
        retained.push_back(v);
    }
    views=std::move(retained);
}
}
