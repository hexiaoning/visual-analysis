#include "sharp_views.h"
#include "structure_bank.h"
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

// Preserve the location and sign of existing contours. A local projection
// separates texture reinforcing the observed band from unsupported changes.
// On weak edges, spend less of the budget on new high-frequency structure.
Mat contourTexture(const Mat& phase,const Mat& rendered) {
    checkImage(phase);
    checkImage(rendered);
    const Mat y=yPlane(phase);
    const Mat proposal=yPlane(rendered)-y;
    const Mat edge=blurY(y,.55)-blurY(y,2.1);
    auto mean=[](const Mat& v) {
        Mat out;
        boxFilter(v,out,-1,Size(13,13));
        return out;
    };
    const Mat strength=mean(edge.mul(edge));
    const Mat power=mean(proposal.mul(proposal));
    const Mat cross=mean(edge.mul(proposal));
    Mat aligned,coherence,budget;
    sqrt((strength+1.).mul(power+.5),budget);
    cv::max(cross/budget,0.,coherence);
    cv::min(coherence,1.,coherence);
    cv::max(cross/(strength+1.),0.,aligned);
    const Mat residual=proposal-aligned.mul(edge);
    cv::min(aligned,.16,aligned);
    sqrt((strength+.1)/(power+1.),budget);
    cv::min(budget,.55,budget);
    // Use coherent residual detail along strong edges. Cap the amplitude
    // of new texture in areas with little decoder/phase agreement.
    const Mat gain=budget.mul(.11+.68*coherence);
    const Mat transfer=aligned.mul(edge)+gain.mul(residual);
    Mat delta=transfer-blurY(transfer,2.5);
    cv::max(delta,-18.,delta);
    cv::min(delta,18.,delta);
    Mat rgb,out;
    cvtColor(delta,rgb,COLOR_GRAY2BGR);
    phase.convertTo(out,CV_32F);
    out+=rgb;
    out.convertTo(out,CV_8U);
    return out;
}

// Compare motion hypotheses at the same face position, not at the same
// time index. The direction of a trajectory is ambiguous in one exposure.
namespace {
Mat windowMean(const Mat& x) {
    Mat mean;
    boxFilter(x,mean,-1,Size(17,17));
    return mean;
}
Mat coherence(const Mat& x,const Mat& y,double noise) {
    Mat scale,score;
    sqrt((windowMean(x.mul(x))+noise).mul(windowMean(y.mul(y))+noise),scale);
    cv::max(windowMean(x.mul(y))/scale,0.,score);
    cv::min(score,1.,score);
    return score;
}

std::array<Mat,3> consensusStages(const Mat& phase,const Mat& photo,
                                   const std::array<Sequence,3>& paths) {
    const Mat y=yPlane(phase),z=yPlane(photo);
    const Mat anchor=structure(phase);
    const Mat low=blurY(y,6.);
    const Mat mid=blurY(y,1.6)-low;
    const Mat high=y-blurY(y,1.6);
    Mat sum=Mat::zeros(y.size(),CV_32F);
    Mat mass=Mat::zeros(y.size(),CV_32F);
    Mat agreement=Mat::zeros(y.size(),CV_32F);
    for (const auto& path : paths) {
        double best=-2.;
        Point offset;
        int slot=0;
        for (int j=0;j<4;++j) {
            Point d;
            const double score=locate(anchor,structure(path[j]),d,20)-.002*norm(d);
            if (score>best || (score==best && (d.y < -offset.y || (d.y == -offset.y && d.x < -offset.x)))) {
                best=score;
                offset=-d;
                slot=j;
            }
        }
        if (best<.70) continue;
        // Keep the anchor at the uncovered border. Reflected pixels
        // must not vote for a contour outside the measured overlap.
        Mat p=y.clone();
        const Rect extent({},p.size());
        const Rect overlap=extent & (extent+offset);
        yPlane(path[slot])(overlap-offset).copyTo(p(overlap));
        const Mat base=blurY(p,6.);
        const Mat band=blurY(p,1.6)-base;
        const Mat fit=coherence(mid,band,2.);
        const Mat confidence=fit.mul(fit);
        // Trim residuals, so one displaced eyelid cannot introduce
        // a second edge into the central estimate.
        const Mat delta=p-base-(y-low);
        Mat trimmed;
        cv::min(delta,12.,trimmed);
        cv::max(trimmed,-12.,trimmed);
        sum+=confidence.mul(trimmed);
        mass+=confidence;
        agreement+=fit.mul(coherence(high,p-blurY(p,1.6),.65));
    }
    const Mat body=y+sum/(1.5+mass);
    const Mat support=agreement/3.;
    const Mat fine=body-blurY(body,1.6);
    const Mat source=blurY(body,1.6)-blurY(body,6.);
    const Mat decoded=blurY(z,1.6)-blurY(z,6.);
    // Transfer sharper texture when the underlying contour is present.
    // In areas where the decoder disagrees, keep the motion estimate.
    const Mat compatible=coherence(source,decoded,2.);
    const Mat blend=blurY(compatible.mul(.78-.45*support),1.5);
    const Mat corrected=body+blend.mul(decoded-source);
    const Mat mix=blurY((.87*compatible).mul(1.-.56*support),1.5);
    const Mat value=corrected+mix.mul(z-blurY(z,1.6)-fine);
    // Restore contrast lost to subpixel averaging only on supported edges.
    const Mat reinforce=.12+.20*support+.12*compatible;
    const Mat output=value+reinforce.mul(blurY(value,.65)-blurY(value,2.2));
    auto paint=[&](const Mat& v) {
        Mat delta,rgb,out;
        cvtColor(v-y,delta,COLOR_GRAY2BGR);
        phase.convertTo(rgb,CV_32F);
        rgb+=delta;
        rgb.convertTo(out,CV_8U);
        return out;
    };
    return {paint(body),paint(value),paint(output)};
}
}


std::vector<SharpView> contourMotion(const Mat& raw,const std::vector<SharpView>& initial,
                                    const std::array<Sequence,3>& paths,const std::vector<Mat>& phases,
                                    const std::vector<Mat>& drafts,const std::vector<Mat>& rendered,
                                    bool photographic,std::vector<std::array<Mat,3>>* audit,bool consensus) {
    if (consensus && !photographic) throw std::invalid_argument("Consensus requires registered drafts.");
    checkImage(raw);
    if (phases.size()>8 || initial.size()>8 || drafts.size()!=rendered.size() ||
        (!drafts.empty() && drafts.size()!=phases.size()))
        throw std::invalid_argument("Inconsistent motion texture bank.");
    for (const auto& v : initial) checkImage(v.image);
    for (const auto& p : phases) checkImage(p);
    if (audit) audit->clear();
    if (drafts.empty()) {
        if (!photographic) return initial;
        std::vector<SharpView> relit;
        for (const auto& v : initial) {
            SharpView p{relightExpression(raw,v.image)};
            if (v.hypothesis<16 || v.hypothesis>=24 || !assessStructure(raw,p) ||
                p.detail<1.60 || p.replay<v.replay-.01) return initial;
            for (const auto& old : relit) if (!separate(p.image,old.image)) return initial;
            p.hypothesis=v.hypothesis+24;
            relit.push_back(p);
        }
        return relit;
    }
    for (const auto& p : drafts) checkImage(p);
    for (const auto& p : rendered) checkImage(p);
    for (const auto& path : paths) for (const auto& f : path) checkImage(f);
    const auto limit=std::max(phases.size(),initial.size());
    std::vector<SharpView> result;
    auto accept=[&](const SharpView& v) {
        if (result.size()>=limit || v.detail<1.60 || v.detail>7.50) return false;
        for (const auto& other : result) if (!separate(v.image,other.image)) return false;
        result.push_back(v);
        return true;
    };
    std::array<double,3> before{-1.,-1.,-1.};
    std::vector<SharpView> joint;
    for (int i=0;i<int(phases.size());++i) {
        SharpView v;
        if (photographic) {
            auto stages=photographStages(phases[i],drafts[i]);
            if (consensus) stages=consensusStages(phases[i],stages.back(),paths);
            v.image=stages.back();
            if (audit) audit->push_back(stages);
        } else v.image=contourTexture(phases[i],rendered[i]);
        if (assessStructure(raw,v)) {
            // For a single well-supported position with substantial fine
            // contrast, test a sharper reconstruction before transferring
            // small residuals. Never show two versions of the same pose.
            if (!photographic && phases.size()==1 && v.replay>=.965 && v.detail>=3.) {
                SharpView p{projectAppearance(phases[i],drafts[i])};
                p.hypothesis=40+i;
                if (assessStructure(raw,p) && p.replay>=v.replay-.01 &&
                    p.detail>v.detail && accept(p)) continue;
            }
            v.hypothesis=(photographic ? 32 : 24)+i;
            accept(v);
            continue;
        }
        // A single displaced endpoint can disagree with the exposure
        // even if the exposure containing that endpoint is supported.
        v.detail=detail(v.image);
        if (v.detail<1.60 || v.detail>7.50) continue;
        const Mat pose=structure(v.image);
        double best=-1.;
        for (int b=0;b<3;++b) {
            if (before[b]<0.) before[b]=adjacentAgreement(raw,paths[b]);
            if (before[b]<=0.) continue;
            int slot=-1;
            double nearest=.80;
            for (int t=0;t<4;++t) {
                const Mat x=structure(paths[b][t])(face);
                const Mat y=pose(face);
                const double similarity=x.dot(y)/std::max(1.,norm(x)*norm(y));
                if (similarity>nearest) { nearest=similarity; slot=t; }
            }
            if (slot<0) continue;
            auto proposal=paths[b];
            proposal[slot]=v.image;
            const double after=adjacentAgreement(raw,proposal);
            if (after<=0. || after<before[b]-.015) continue;
            const double score=after+.25*nearest;
            if (score>best) {
                best=score;
                v.support=after;
                v.hypothesis=64+12*i+4*b+slot;
            }
        }
        if (best>=0.) {
            if (photographic) joint.push_back(v); else accept(v);
        }
    }
    for (const auto& v : joint) accept(v);
    for (const auto& v : initial) {
        if (result.size()>=limit) break;
        if (v.hypothesis<8 && !result.empty()) continue;
        accept(v);
    }
    return result;
}

// Promote the registered image only when the added optical blur was
// unnecessary for replay. Recheck the entire set after each replacement.
void preferPhotoDetail(const Mat& raw,const std::vector<std::array<Mat,3>>& stages,
                       std::vector<SharpView>& selected) {
    checkImage(raw);
    if (stages.size()>8 || selected.size()>8)
        throw std::invalid_argument("Invalid photographic detail bank.");
    for (const auto& s : stages) for (const auto& image : s) checkImage(image);
    for (const auto& v : selected) {
        checkImage(v.image);
        if (v.hypothesis<32 || v.hypothesis>=40) continue;
        const auto slot=size_t(v.hypothesis-32);
        if (slot>=stages.size() || norm(v.image,stages[slot][2],NORM_INF)>0.)
            throw std::invalid_argument("Mismatched photographic stage.");
    }
    for (auto& v : selected) {
        if (v.hypothesis<32 || v.hypothesis>=40) continue;
        SharpView sharper{stages[v.hypothesis-32][1]};
        if (!assessStructure(raw,sharper) || sharper.detail<=v.detail*1.08 ||
            sharper.replay<v.replay || sharper.replay<.95) continue;
        if (!std::all_of(selected.begin(),selected.end(),[&](const SharpView& other) {
            return &v==&other || separate(sharper.image,other.image);
        })) continue;
        sharper.hypothesis=v.hypothesis+16;
        v=sharper;
    }
}
}
