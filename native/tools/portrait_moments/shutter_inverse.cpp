#include "sharp_views.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace portrait_moments {
namespace {
using namespace cv;
using Sequence=std::array<Mat,4>;
const Rect face(134,180,242,219);
constexpr double weights[4]={1./6.,2./6.,2./6.,1./6.};

void checkImage(const Mat& a) {
    if (a.size()!=Size(512,512) || a.type()!=CV_8UC3)
        throw std::invalid_argument("Expected aligned BGR exposure images.");
}
Mat yPlane(const Mat& p) {
    Mat f,y;
    p.convertTo(f,CV_32F);
    cvtColor(f,y,COLOR_BGR2GRAY);
    return y;
}
Mat blurY(const Mat& x,double sigma) {
    Mat out;
    GaussianBlur(x,out,{},sigma);
    return out;
}
Mat structure(const Mat& p) {
    const Mat y=yPlane(p);
    return blurY(y,3.)-blurY(y,14.);
}
Mat shift(const Mat& x,Point d) {
    if (!d.x && !d.y) return x;
    Mat out;
    warpAffine(x,out,Matx23d(1,0,d.x,0,1,d.y),x.size(),INTER_NEAREST,BORDER_REFLECT_101);
    return out;
}
double locate(const Mat& a,const Mat& b,Point& d,int radius) {
    Mat scores;
    matchTemplate(b(face+Size(2*radius,2*radius)-Point(radius,radius)),a(face),scores,TM_CCOEFF_NORMED);
    double value;
    minMaxLoc(scores,nullptr,&value,nullptr,&d);
    d-=Point(radius,radius);
    return value;
}
Mat integrate(const Sequence& frame) {
    return (frame[0]+frame[3]+2.*(frame[1]+frame[2]))/6.;
}
double detail(const Mat& p) {
    Mat y,f;
    cvtColor(p,y,COLOR_BGR2GRAY);
    y.convertTo(f,CV_32F);
    const Mat band=blurY(f,.65)-blurY(f,2.2);
    Scalar mu,sd;
    meanStdDev(band(face),mu,sd);
    return sd[0];
}
bool separate(const Mat& a,const Mat& b) {
    if (!differentShutterViews(a,b)) return false;
    auto changed=[](const Mat& p,const Mat& q) {
        const auto gap=localAppearanceResiduals(p,q);
        return std::count_if(gap.begin(),gap.end(),[](double x){return x>=.18;})>=2;
    };
    if (!changed(a,b)) return false;
    // Local template searches have finite range. Explicitly compensate
    // large translations before counting a new appearance.
    Point d;
    locate(structure(a),structure(b),d,52);
    return norm(d)<14. || changed(a,shift(b,-d));
}
}

Sequence shutterInverse(const Mat& raw, const Sequence& frames, const std::vector<Mat>& drafts,
                        std::array<Point,4>& offsets) {
    checkImage(raw);
    for (const Mat& f : frames) checkImage(f);
    if (drafts.empty() || drafts.size()>8) throw std::invalid_argument("Missing or excessive decoder drafts.");
    std::vector<Mat> guides;
    for (const auto& p : drafts) {checkImage(p);guides.push_back(structure(p));}
    const Mat origin=structure(raw);
    Sequence prior, luminance;
    for (int i=0;i<4;++i) {
        const Mat pose=structure(frames[i]);
        locate(origin,pose,offsets[i],24);
        int donor=0;
        double best=-2.;
        Point translation{};
        for (int j=0;j<int(guides.size());++j) {
            Point d;
            const double score=locate(pose,guides[j],d,32)-.001*norm(d);
            if (score>best) { donor=j; translation=-d; best=score; }
        }
        // Each time step keeps its own local geometry. Only the fine
        // decoder detail travels from the closest supported appearance.
        prior[i]=phaseTexture(frames[i],shift(drafts[donor],translation));
        luminance[i]=yPlane(prior[i]);
    }
    const Mat measurement=yPlane(raw);
    Mat latent=Mat::zeros(raw.size(),CV_32F);
    Sequence current;
    for (int i=0;i<4;++i) current[i]=luminance[i].clone();
    // In the common face coordinates, the exposure operator is a sum
    // of translations. Pull the residual back along all four shifts,
    // then reapply their forward shifts to update the entire exposure.
    for (int step=0;step<3;++step) {
        const Mat error=measurement-integrate(current);
        const Mat signal=blurY(error,.7)-blurY(error,7.);
        Mat gradient=Mat::zeros(raw.size(),CV_32F);
        for (int i=0;i<4;++i) gradient+=weights[i]*shift(signal,-offsets[i]);
        latent=.90*latent+.78*gradient;
        cv::max(latent,-16.,latent);
        cv::min(latent,16.,latent);
        for (int i=0;i<4;++i) current[i]=luminance[i]+shift(latent,offsets[i]);
    }
    Sequence out;
    for (int i=0;i<4;++i) {
        Mat delta,color;
        cvtColor(shift(latent,offsets[i]),delta,COLOR_GRAY2BGR);
        prior[i].convertTo(color,CV_32F);
        color+=delta;
        color.convertTo(out[i],CV_8U);
    }
    return out;
}

std::vector<SharpView> integrateMotion(const Mat& raw,const std::vector<SharpView>& initial,
                                      const std::array<Sequence,3>& paths,const std::vector<Mat>& drafts,
                                      std::array<ShutterFit,3>* audit) {
    checkImage(raw);
    if (audit) *audit={};
    std::vector<SharpView> result=initial;
    for (const auto& v : initial) checkImage(v.image);
    if (drafts.empty()) return result;
    std::vector<SharpView> extra;
    for (int b=0;b<3;++b) {
        ShutterFit fit;
        fit.before=adjacentAgreement(raw,paths[b]);
        if (fit.before>0.) {
            fit.frames=shutterInverse(raw,paths[b],drafts,fit.offsets);
            fit.after=adjacentAgreement(raw,fit.frames);
            if (fit.after>0. && fit.after>=fit.before-.015) {
                for (int i : {1,2,0,3}) {
                    SharpView v{fit.frames[i]};
                    v.detail=detail(v.image);
                    if (v.detail<1.6 || v.detail>7.5) continue;
                    v.support=fit.after;
                    v.hypothesis=48+b*4+i;
                    extra.push_back(v);
                }
            }
        }
        if (audit) (*audit)[b]=fit;
    }
    std::stable_sort(extra.begin(),extra.end(),[](const SharpView& a,const SharpView& b) {
        return a.support+.015*std::min(4.,a.detail)>b.support+.015*std::min(4.,b.detail);
    });
    for (const auto& v : extra) {
        if (result.size()>=8) break;
        if (std::all_of(result.begin(),result.end(),[&](const auto& w){return separate(v.image,w.image);}))
            result.push_back(v);
    }
    return result;
}
}
