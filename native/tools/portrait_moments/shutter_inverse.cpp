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

// A four-position exposure has three independent directions in which
// brightness can change without changing the recorded temporal average.
// Apply odd changes at the outer and inner pairs and an even change
// between them. Use integer arithmetic so clipping cannot break replay.
namespace {
Sequence redistribute(const Sequence& path,const Sequence& change) {
    Sequence out;
    for (int i=0;i<4;++i) out[i]=path[i].clone();
    for (int y=0;y<path[0].rows;++y) {
        std::array<Vec3b*,4> rows;
        for (int i=0;i<4;++i) rows[i]=out[i].ptr<Vec3b>(y);
        for (int x=0;x<path[0].cols;++x) {
            int lo[4],hi[4];
            float u[4];
            for (int i=0;i<4;++i) {
                const auto& c=rows[i][x];
                lo[i]=std::max(-18,-int(std::min({c[0],c[1],c[2]})));
                hi[i]=std::min(18,255-int(std::max({c[0],c[1],c[2]})));
                u[i]=change[i].ptr<float>(y)[x];
            }
            const int v=std::clamp(cvRound((u[0]+u[3]-u[1]-u[2])/6.f),
                std::max({lo[0]/2,lo[3]/2,-hi[1],-hi[2]}),
                std::min({hi[0]/2,hi[3]/2,-lo[1],-lo[2]}));
            auto odd=[&](int i,int j,int base) {
                const int d=std::clamp(cvRound((u[i]-u[j])*.5f),
                    std::max(lo[i]-base,base-hi[j]),std::min(hi[i]-base,base-lo[j]));
                for (int c=0;c<3;++c) {
                    rows[i][x][c]=uchar(rows[i][x][c]+base+d);
                    rows[j][x][c]=uchar(rows[j][x][c]+base-d);
                }
            };
            odd(0,3,2*v);
            odd(1,2,-v);
        }
    }
    return out;
}
}

// Require an actual change in the broad shape of a feature after global
// registration. A repositioned or resharpened copy is not another look.
bool differentAppearance(const Mat& a,const Mat& b) {
    checkImage(a);
    checkImage(b);
    if (!differentShutterViews(a,b)) return false;
    const Mat p=structure(a),q=structure(b);
    auto residual=[](const Mat& x,const Mat& y,const Mat& image,const Mat& other) {
        Point d;
        locate(x,y,d,52);
        const auto gaps=localAppearanceResiduals(image,shift(other,-d));
        const std::array<Rect,4> boxes{Rect(139,209,108,62),Rect(265,209,108,62),
                                       Rect(208,271,96,76),Rect(181,336,150,74)};
        int changed=0;
        bool shape=false;
        for (int i=0;i<4;++i) {
            if (gaps[i]<.10) continue;
            ++changed;
            Mat r;
            const auto box=boxes[i];
            matchTemplate(y(box+d+Size(4,4)-Point(2,2)),x(box),r,TM_CCOEFF_NORMED);
            double best;
            minMaxLoc(r,nullptr,&best);
            if (best<.91 && norm(x(box),NORM_L2)>2.*std::sqrt(double(box.area()))) shape=true;
        }
        return changed>=2 && shape;
    };
    return residual(p,q,a,b) && residual(q,p,b,a);
}

std::array<Mat,4> renderExposure(const Sequence& path,const std::vector<SharpView>& seeds) {
    if (seeds.empty() || seeds.size()>8) throw std::invalid_argument("Expected one to eight decoder anchors.");
    for (const auto& p : path) checkImage(p);
    std::vector<Mat> anchors;
    for (const auto& v : seeds) {
        checkImage(v.image);
        anchors.push_back(structure(v.image));
    }
    Sequence delta;
    for (int i=0;i<4;++i) {
        const Mat broad=structure(path[i]);
        Point offset;
        int source=0;
        double best=-2.;
        for (int j=0;j<int(anchors.size());++j) {
            Point d;
            const double score=locate(broad,anchors[j],d,42)-.001*norm(d);
            if (score>best) {source=j;offset=-d;best=score;}
        }
        const Mat y=yPlane(path[i]);
        Mat z=y.clone();
        const Rect extent({},y.size()), area=extent & (extent+offset);
        yPlane(seeds[source].image)(area-offset).copyTo(z(area));
        const Mat base=blurY(y,1.4), target=blurY(z,1.4);
        const Mat mid=base-blurY(y,6.), donor=target-blurY(z,6.);
        const Mat fit=coherence(mid,donor,2.);
        const Mat texture=(z-target)-(y-base);
        const Mat transfer=.65*texture+.30*(donor-mid);
        // Small contours can move across the shutter even when their
        // temporal mean has almost no contrast. Never transfer DC colour.
        delta[i]=fit.mul(transfer)+.32*(blurY(y,.65)-blurY(y,2.2));
    }
    return redistribute(path,delta);
}

void extendAppearances(const Mat& raw,const std::array<Sequence,3>& paths,
                       std::vector<SharpView>& views,std::array<ShutterFit,3>* audit) {
    checkImage(raw);
    if (views.size()>8) throw std::invalid_argument("Too many initial appearances.");
    if (audit) *audit={};
    if (views.empty() || views.size()==8) return;
    std::vector<SharpView> proposals;
    for (int b=0;b<3;++b) {
        ShutterFit fit;
        fit.before=adjacentAgreement(raw,paths[b]);
        if (fit.before<=0.) continue;
        fit.frames=renderExposure(paths[b],views);
        fit.after=adjacentAgreement(raw,fit.frames);
        if (audit) (*audit)[b]=fit;
        if (fit.after<=0. || fit.after<fit.before-.001) continue;
        for (int t : {0,3,1,2}) {
            SharpView v{fit.frames[t]};
            v.detail=detail(v.image);
            if (v.detail<1.60 || v.detail>7.50) continue;
            v.support=fit.after;
            v.hypothesis=160+4*b+t;
            proposals.push_back(v);
        }
    }
    std::stable_sort(proposals.begin(),proposals.end(),[](const SharpView& a,const SharpView& b) {
        return a.support+.01*std::min(4.,a.detail)>b.support+.01*std::min(4.,b.detail);
    });
    for (const auto& v : proposals) {
        if (views.size()>=8) break;
        if (std::all_of(views.begin(),views.end(),[&](const auto& w) {
            return differentAppearance(v.image,w.image);
        })) views.push_back(v);
    }
}

// Each upgraded appearance carries its own four-position explanation.
// An alternative is never shown alongside the softer image it replaces.
void preferExposureDetail(const Mat& raw,const std::vector<Mat>& drafts,
                          const std::array<ShutterFit,3>& paths,std::vector<SharpView>& views) {
    checkImage(raw);
    if (drafts.empty() || drafts.size()>8 || views.size()>8)
        throw std::invalid_argument("Invalid exposure refinement bank.");
    for (const auto& f : drafts) checkImage(f);
    for (const auto& v : views) {
        checkImage(v.image);
        if (v.hypothesis<160) continue;
        if (v.hypothesis>=172) throw std::invalid_argument("Invalid exposure position.");
        const int j=v.hypothesis-160;
        const auto& path=paths[j/4];
        for (const auto& f : path.frames) checkImage(f);
        if (path.after<=0. || norm(path.frames[j%4],v.image,NORM_INF)>0.)
            throw std::invalid_argument("Incorrect exposure for refinement.");
    }
    for (auto& v : views) {
        if (v.hypothesis<160) continue;
        const int j=v.hypothesis-160;
        const auto& trace=paths[j/4];
        const Mat broad=structure(v.image);
        Mat donor;
        double best=-2.;
        for (const auto& draft : drafts) {
            Point d;
            const double score=locate(broad,structure(draft),d,48)-.001*norm(d);
            if (score>best) {best=score;donor=shift(draft,-d);}
        }
        if (best<.65) continue;
        const Mat proposal=photographStages(v.image,donor)[1];
        const Mat diff=yPlane(proposal)-yPlane(v.image);
        Sequence delta;
        for (auto& d : delta) d=Mat::zeros(raw.size(),CV_32F);
        delta[j%4]=1.18*(diff-blurY(diff,6.));
        auto frames=redistribute(trace.frames,delta);
        SharpView trial{frames[j%4]};
        trial.detail=detail(trial.image);
        if (trial.detail<=v.detail*1.08 || trial.detail>7.5) continue;
        trial.support=adjacentAgreement(raw,frames);
        if (trial.support<=0. || trial.support<trace.after-.001) continue;
        if (!std::all_of(views.begin(),views.end(),[&](const SharpView& other) {
            return &v==&other || differentAppearance(trial.image,other.image);
        })) continue;
        trial.hypothesis=v.hypothesis+12;
        v=trial;
    }
}

// The doubled-angle representation is invariant to reversing the shutter.
// Coefficients fitted on 56 paired bursts. See round 807 velocity.py.
Point2d shutterAxis(const Mat& raw) {
    checkImage(raw);
    constexpr double weightsByScale[]={-.5232598318984775,21.386797291460727,47.363873424657754,
                                         28.252927105445934,-14.19529693046921,-67.3004898716598};
    Mat y;
    cvtColor(raw,y,COLOR_BGR2GRAY);
    y.convertTo(y,CV_32F);
    Point2d v{};
    int j=0;
    const Rect region(120,162,272,248);
    for (double s : {.85,1.55,2.65,4.5,7.,10.5}) {
        const Mat b=blurY(y,s);
        Mat dx,dy,e;
        Sobel(b,dx,CV_32F,1,0,3,.125);
        Sobel(b,dy,CV_32F,0,1,3,.125);
        blur(dx.mul(dx)+dy.mul(dy),e,Size(45,45));
        e+=.018;
        const Mat c=(dy.mul(dy)-dx.mul(dx))/e, t=(-2.*dx.mul(dy))/e;
        v+=Point2d(mean(c(region))[0],mean(t(region))[0])*weightsByScale[j++];
    }
    const double theta=.5*std::atan2(v.y,v.x);
    return Point2d(std::cos(theta),std::sin(theta))*norm(v);
}

namespace {
Mat translateExposure(const Mat& x,Point2d step) {
    Mat out;
    warpAffine(x,out,Matx23d(1,0,step.x,0,1,step.y),x.size(),INTER_LINEAR,BORDER_REFLECT_101);
    return out;
}


// Fit the transfer of contrast from a sharp draft through an exposure.
// Estimate the tone curve *after* integration, then correct the latent
// in moving coordinates. Never paste a static face over a moving one.
Sequence exposeDraft(const Mat& raw,const Mat& draft,Point2d travel) {
    auto project=[&](const Mat& x) {
        Sequence v;
        for (int i=0;i<4;++i) v[i]=translateExposure(x,travel*(i/3.-.5));
        return integrate(v);
    };
    const Mat y=yPlane(raw), z=yPlane(draft);
    const Mat rendered=project(z);
    Point offset;
    locate(blurY(y,3.)-blurY(y,14.),blurY(rendered,3.)-blurY(rendered,14.),offset,23);
    const Mat anchor=shift(z,-offset), target=shift(rendered,-offset);
    auto pool=[](const Mat& m,int size) {
        Mat out;
        blur(m,out,Size(size,size));
        return out;
    };
    const Mat p=blurY(y,1.45)-pool(y,33);
    const Mat q=blurY(target,1.45)-pool(target,33);
    Mat gain;
    sqrt((pool(p.mul(p),51)+5.)/(pool(q.mul(q),51)+5.),gain);
    cv::min(gain,1.40,gain);
    cv::max(gain,.22,gain);
    gain=pool(gain,21);
    const Mat observed=blurY(y,.78);
    const Mat estimate=pool(y,37)+gain.mul(anchor-pool(target,37));
    const Mat prior=blurY(estimate,.65);
    Mat latent=prior.clone();
    for (int i=0;i<5;++i) {
        const Mat err=observed-project(latent);
        const Mat step=project(err);
        latent=latent+1.25*step+.135*(prior-latent);
    }
    // Apply the learned face prior only within the portrait window.
    Mat mask=Mat::zeros(y.size(),CV_32F);
    ellipse(mask,Point(256,278),Size(157,173),0.,0.,360.,Scalar(1.),FILLED);
    mask=pool(pool(mask,41),41);
    const Mat base=y+.45*(observed-blurY(y,2.2));
    const Mat value=base+mask.mul(latent-base);
    Mat color,delta;
    raw.convertTo(color,CV_32F);
    cvtColor(value-y,delta,COLOR_GRAY2BGR);
    color+=delta;
    Sequence path;
    for (int i=0;i<4;++i) translateExposure(color,travel*(i/3.-.5)).convertTo(path[i],CV_8U);
    return path;
}
}

// Choose a representative for a long shutter. A change of camera
// position alone must not produce an extra appearance in the gallery.
void preferTravel(const Mat& raw,const std::vector<Mat>& drafts,std::vector<SharpView>& views) {
    checkImage(raw);
    if (views.size()>8 || drafts.size()>8) throw std::invalid_argument("Too many input views.");
    for (const auto& p : drafts) checkImage(p);
    for (const auto& v : views) checkImage(v.image);
    if (drafts.empty() || views.empty()) return;
    const auto velocity=shutterAxis(raw);
    if (norm(velocity)<.75) return;
    const Mat source=structure(raw)(face);
    if (norm(source)<1.) return;
    const auto travel=velocity*(38./norm(velocity));
    for (auto& current : views) {
        if (current.hypothesis<32 || current.hypothesis>=32+int(drafts.size())) continue;
        const int j=current.hypothesis-32;
        const auto path=exposeDraft(raw,drafts[j],travel);
        const double agreement=adjacentAgreement(raw,path);
        if (agreement<.98) continue;
        // A good average alone can hide displaced or doubled contours.
        // Also check each representative against the input at zero shift.
        double best=.90;
        SharpView replacement;
        for (int i : {1,2}) {
            const Mat q=structure(path[i])(face);
            const double similarity=q.dot(source)/std::max(1.,norm(q)*norm(source));
            if (similarity<=best || differentAppearance(path[i],current.image)) continue;
            const double energy=detail(path[i]);
            if (energy<std::max(1.60,.85*current.detail) || energy>7.50) continue;
            if (!std::all_of(views.begin(),views.end(),[&](const auto& other) {
                return &other==&current || differentAppearance(path[i],other.image);
            })) continue;
            best=similarity;
            replacement=SharpView{path[i]};
            replacement.support=agreement;
            replacement.detail=energy;
            replacement.hypothesis=196+12*j+8+i;
        }
        if (best>.90) current=replacement;
    }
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
