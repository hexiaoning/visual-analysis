#include "../../src/portrait_crop.h"
#include "exposure_contrast.h"
#include "gradient_correction.h"
#include "sharp_views.h"
#include "observation_window.h"
#include "motion_guide.h"
#include "structure_bank.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <source_location>
#include <string>

using namespace portrait_moments;

namespace {
void require(bool ok,std::source_location location=std::source_location::current()) {
    if (!ok)
        throw std::runtime_error("Contrast invariant failed on line "+std::to_string(location.line()));
}

template<typename Fn>
void expectInvalid(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid input rejection.");
}
}

static void checkObservationWindow() {
    using namespace cv;
    Mat sample(512,512,CV_8UC3);
    RNG random(9011);
    random.fill(sample,RNG::UNIFORM,0,255);
    const Mat keep=sample.clone();
    expectInvalid([&]{observationWindow(sample.row(0));});
    std::vector<SharpView> noPrior;
    expectInvalid([&]{refineAperture(sample.col(1),noPrior);});
    require(!refineAperture(sample,noPrior));
    SharpView trial{sample};
    trial.hypothesis=32;
    trial.replay=1.;
    std::vector<SharpView> prior{trial};
    require(!refineAperture(sample,prior));
    prior[0].image=sample.row(0);
    expectInvalid([&]{refineAperture(sample,prior);});
    auto clear=observationWindow(sample);
    require(clear.detected==0 && clear.uncertain==0 && countNonZero(clear.valid)==512*512);
    Mat flat(sample.size(),sample.type(),Scalar::all(57));
    require(observationWindow(flat).detected==0);
    Mat padded;
    copyMakeBorder(sample(Rect(0,0,412,428)),padded,84,0,100,0,BORDER_REFLECT_101|BORDER_ISOLATED);
    auto window=observationWindow(padded);
    require(window.detected==2 && !window.uncertain);
    require(window.valid.at<uchar>(41,256)==0 && window.valid.at<uchar>(256,61)==0);
    const Rect interior(100,84,412,428);
    require(countNonZero(window.valid(interior))==interior.area());
    auto shown=window.render(padded);
    expectInvalid([&]{differentVisibleContours(sample,sample,flat);});
    expectInvalid([&]{transferSupportedDetail(flat.row(0),sample);});
    expectInvalid([&]{refineAsymmetric(flat.col(0),window,prior);});
    require(!refineAsymmetric(sample,window,noPrior));
    Mat translated,tone,defocused,sharpened;
    warpAffine(sample,translated,Matx23d(1.,0.,17.25,0.,1.,-12.5),sample.size(),INTER_CUBIC,BORDER_REFLECT_101);
    sample.convertTo(tone,CV_8U,.70,25.);
    GaussianBlur(sample,defocused,{},1.6);
    addWeighted(sample,1.75,defocused,-.75,0.,sharpened);
    for (const auto& v:{sample,translated,tone,sharpened})
        require(!differentVisibleContours(sample,v,clear.valid));
    Mat open=flat.clone(),closed=flat.clone();
    for (const Point center:{Point(192,239),Point(320,239)}) {
        ellipse(open,center,Size(32,15),0,0,360,Scalar::all(180),4,LINE_AA);
        circle(open,center,8,Scalar::all(130),-1,LINE_AA);
        line(closed,center-Point(32,0),center+Point(32,0),Scalar::all(180),4,LINE_AA);
    }
    // A straight isolated stroke can match either side of the oval.
    // Supply common corner landmarks so the correspondence is unique.
    for (const Point center:{Point(192,239),Point(320,239)}) {
        for (Mat* v:{&open,&closed}) {
            for(int side:{-1,1})
                circle(*v,center+Point(side*35,-9),5,Scalar::all(235),-1,LINE_AA);
            line(*v,center-Point(28,21),center+Point(16,-22),Scalar::all(153),3,LINE_AA);
        }
    }
    require(differentVisibleContours(open,closed,clear.valid));
    Mat hidden=clear.valid.clone();
    hidden(Rect(242,180,158,129)).setTo(0);
    require(!differentVisibleContours(open,closed,hidden));
    require(norm(transferSupportedDetail(flat,flat),flat,NORM_INF)==0.);
    expectInvalid([&]{window.render(flat.col(0));});
    Mat alpha,base;
    extractChannel(shown,alpha,3);
    cvtColor(shown,base,COLOR_BGRA2BGR);
    require(norm(base,padded,NORM_INF)==0. && norm(alpha,window.valid,NORM_INF)==0.);
    Mat other=padded.clone();
    other.setTo(Scalar::all(255),window.valid==0);
    std::vector<SharpView> trials{SharpView{padded},SharpView{other}};
    removeReflectedDuplicates(padded,window,trials);
    require(trials.size()==1);
    Mat ambiguous;
    copyMakeBorder(sample(Rect(0,0,512,290)),ambiguous,222,0,0,0,BORDER_REFLECT_101|BORDER_ISOLATED);
    auto undecided=observationWindow(ambiguous);
    require(undecided.uncertain==1 && countNonZero(undecided.valid)==512*512);
    require(norm(keep,sample,NORM_INF)==0.);
}

static void checkReflectance() {
    const cv::Mat flat(512, 512, CV_8UC3, cv::Scalar(45, 44, 115));
    SharpView invalid{flat};
    require(!assessDirectional(flat,invalid));
    expectInvalid([&] { assessDirectional(flat.row(0),invalid); });
    cv::Mat texture(512,512,CV_8UC3), observed;
    cv::RNG random(6219);
    random.fill(texture,cv::RNG::UNIFORM,0,255);
    cv::GaussianBlur(texture,texture,{},2.);
    cv::blur(texture,observed,{37,1});
    cv::warpAffine(observed,observed,cv::Matx23d(1,0,21,0,1,-9),texture.size());
    std::array<cv::Mat, 4> path;
    cv::Mat integral = cv::Mat::zeros(texture.size(), CV_32FC3);
    for (int i = 0; i < 4; ++i) {
        cv::warpAffine(texture, path[i], cv::Matx23d(1,0,i*4-6,0,1,0), texture.size());
        cv::accumulateWeighted(path[i], integral, 1. / (i + 1));
    }
    cv::Mat average;
    integral.convertTo(average, CV_8U);
    {
        auto checked=path;
        auto constant=path;
        constant.fill(texture);
        std::vector<SharpView> solo{{texture,.93,1.7,0.,2}};
        auto blended=solo;
        require(balanceCentralPhase(texture,constant,blended));
        require(blended.front().hypothesis==26 && blended.front().replay>.99);
        require(cv::norm(blended.front().image,texture,cv::NORM_INF)==0.);
        blended=solo;
        blended.front().detail=9.;
        require(!balanceCentralPhase(texture,constant,blended) && blended.front().hypothesis==2);
        require(preferCentralPhase(texture,constant,solo));
        require(solo.front().hypothesis==26 && solo.front().replay>.99);
        auto doubled=solo;
        doubled.push_back(solo.front());
        require(!preferCentralPhase(texture,constant,doubled));
        require(!balanceCentralPhase(texture,constant,doubled));
        solo.front().hypothesis=6;
        require(!preferCentralPhase(texture,constant,solo));
        solo.front().hypothesis=2;
        solo.front().replay=1.;
        require(!preferCentralPhase(texture,constant,solo));
        constant[1]=flat.row(0);
        expectInvalid([&]{preferCentralPhase(texture,constant,solo);});
        require(adjacentAgreement(average,path)>=.90);
        {
            std::array<cv::Point,4> offsets{};
            expectInvalid([&]{shutterInverse(average,path,{},offsets);});
            expectInvalid([&]{shutterInverse(average,path,{flat.row(0)},offsets);});
            auto bad=path;
            bad[3]=flat.col(0);
            expectInvalid([&]{shutterInverse(average,bad,{texture},offsets);});
            const auto direct=shutterInverse(average,path,{texture},offsets);
            auto backwards=path;
            std::reverse(backwards.begin(),backwards.end());
            const auto reverse=shutterInverse(average,backwards,{texture},offsets);
            for (int i=0;i<4;++i) {
                require(direct[i].type()==CV_8UC3 && direct[i].size()==texture.size());
                require(cv::norm(direct[i],reverse[3-i],cv::NORM_INF)<=1.);
                require(std::abs(offsets[3-i].x-(4*i-6))<=2 && std::abs(offsets[3-i].y)<=1);
            }
            std::array<ShutterFit,3> fit;
            const std::array<std::array<cv::Mat,4>,3> timeline{path,path,path};
            expectInvalid([&]{photographStages(texture,flat.row(0));});
            expectInvalid([&]{relightExpression(flat.col(0),texture);});
            std::vector<SharpView> chosen{{observed,.96,1.8,0.,32}};
            expectInvalid([&]{preferPhotoDetail(texture,{},chosen);});
            expectInvalid([&]{preferPhotoDetail(texture,{{texture,texture,flat}},chosen);});
            preferPhotoDetail(texture,{{texture,flat,observed}},chosen);
            require(chosen.front().hypothesis==32);
            SharpView supported{texture};
            require(assessStructure(texture,supported));
            chosen[0].detail=.80*supported.detail;
            preferPhotoDetail(texture,{{texture,texture,observed}},chosen);
            require(chosen.front().hypothesis==48);
            require(cv::norm(texture,chosen[0].image,cv::NORM_INF)==0.);
            const auto constantStages=photographStages(flat,flat);
            for (const auto& v : constantStages) require(cv::norm(v,flat,cv::NORM_INF)==0.);
            require(cv::norm(relightExpression(texture,texture),texture,cv::NORM_INF)==0.);
            std::vector<std::array<cv::Mat,3>> audit;
            auto photo=contourMotion(average,{},timeline,{texture},{texture},{texture},true,&audit);
            require(audit.size()==1 && photo.size()<=1);
            for (const auto& stage : audit.front()) require(stage.type()==CV_8UC3 && stage.size()==texture.size());
            if (!photo.empty()) require(cv::norm(photo.front().image,audit[0][2],cv::NORM_INF)==0.);
            require(contourMotion(average,{},timeline,{},{},{},true,&audit).empty() && audit.empty());
            expectInvalid([&]{contourTexture(texture,flat.row(0));});
            expectInvalid([&]{contourMotion(average,{},timeline,{texture},{texture},{texture},false,&audit,true);});
            auto invalidTimeline=timeline;
            invalidTimeline[1][2]=texture.row(0);
            expectInvalid([&]{contourMotion(average,{},invalidTimeline,{texture},{texture},{texture},true,&audit,true);});
            const auto combined=contourMotion(average,{},timeline,{texture},{texture},{texture},true,&audit,true);
            require(audit.size()==1 && combined.size()<=1);
            require(cv::norm(texture,audit[0][0],cv::NORM_INF)==0.);
            require(cv::norm(texture,audit[0][2],cv::NORM_INF)>0.);
            auto rev=timeline;
            for (auto& trajectory : rev) std::reverse(trajectory.begin(),trajectory.end());
            std::vector<std::array<cv::Mat,3>> backwardsAudit;
            contourMotion(average,{},rev,{texture},{texture},{texture},true,&backwardsAudit,true);
            for (int i=0;i<3;++i) require(cv::norm(audit[0][i],backwardsAudit[0][i],cv::NORM_INF)==0.);
            const std::array<cv::Mat,4> solid{flat,flat,flat,flat};
            contourMotion(flat,{},{solid,solid,solid},{flat},{texture},{texture},true,&audit,true);
            for (const auto& stage : audit[0]) require(cv::norm(flat,stage,cv::NORM_INF)==0.);
            expectInvalid([&]{contourMotion(average,{},timeline,{texture},{texture},{});});
            require(cv::norm(texture,contourTexture(texture,texture),cv::NORM_INF)==0.);
            require(cv::norm(texture,contourTexture(texture,observed),cv::NORM_INF)<=18.);
            const auto poses=contourMotion(average,{},timeline,{texture,texture},{texture,texture},{texture,texture});
            require(poses.size()<=1);
            const std::vector<SharpView> backup{{texture,.96,2.,0.,17}};
            require(contourMotion(average,backup,timeline,{flat},{},{}).front().hypothesis==17);
            expectInvalid([&]{renderExposure(path,{});});
            expectInvalid([&]{renderExposure(bad,solo);});
            expectInvalid([&]{differentAppearance(flat.row(0),texture);});
            require(!differentAppearance(path.front(),path.back()));
            cv::Mat sharp;
            cv::addWeighted(texture,1.5,observed,-.5,0.,sharp);
            require(!differentAppearance(texture,sharp));
            auto clipped=path;
            clipped[0]=clipped[0].clone();
            clipped[0](cv::Rect(220,200,36,64)).setTo(cv::Scalar(255,0,84));
            const auto rendered=renderExposure(clipped,solo);
            cv::Mat residual=cv::Mat::zeros(texture.size(),CV_32SC3);
            double delta=0.;
            for (int j=0;j<4;++j) {
                cv::Mat a,b;
                clipped[j].convertTo(a,CV_32S);
                rendered[j].convertTo(b,CV_32S);
                delta+=cv::norm(a,b,cv::NORM_INF);
                residual+=(j==0 || j==3 ? 1 : 2)*(b-a);
            }
            require(delta>0. && cv::norm(residual,cv::NORM_INF)==0.);
            auto seed=solo;
            extendAppearances(average,timeline,seed,&fit);
            require(seed.size()==1 && fit[0].after>.90);
            expectInvalid([&]{preferExposureDetail(average,{},fit,seed);});
            auto wrong=seed;
            wrong[0].hypothesis=172;
            expectInvalid([&]{preferExposureDetail(average,{texture},fit,wrong);});
            wrong[0].hypothesis=160;
            wrong[0].image=flat;
            expectInvalid([&]{preferExposureDetail(average,{texture},fit,wrong);});
            preferExposureDetail(average,{texture},fit,seed);
            require(seed.size()==1 && seed[0].hypothesis==solo[0].hypothesis);
            auto tooMany=std::vector<SharpView>(9,solo[0]);
            expectInvalid([&]{extendAppearances(average,timeline,tooMany);});
            expectInvalid([&]{shutterAxis(texture.row(0));});
            expectInvalid([&]{preferTravel(texture,{texture.row(0)},seed);});
            expectInvalid([&]{preferTravel(texture,{texture},tooMany);});
            require(cv::norm(shutterAxis(flat))<.0001);
            auto still=backup;
            preferTravel(texture,{texture},still);
            require(still.size()==1 && still.front().hypothesis==17);
            still.front().hypothesis=32;
            preferTravel(flat,{texture},still);
            require(still.front().hypothesis==32);
            cv::Mat mirrored;
            cv::flip(texture,mirrored,1);
            const auto original=shutterAxis(texture), reflected=shutterAxis(mirrored);
            const cv::Point2d mirroredAxis(original.x,-original.y);
            require(std::min(cv::norm(reflected-mirroredAxis),cv::norm(reflected+mirroredAxis))<.005);
            const auto choices=integrateMotion(average,{},timeline,{texture},&fit);
            require(fit[0].before>.9 && !fit[0].frames[0].empty());
            require(choices.size()<=1);
            require(integrateMotion(average,{},timeline,{},&fit).empty());
            require(fit[0].frames[0].empty());
        }
        auto reversed=path;
        std::reverse(reversed.begin(),reversed.end());
        require(adjacentAgreement(average,reversed)>=.90);
        std::swap(reversed[0],reversed[1]);
        require(adjacentAgreement(average,reversed)==0.);
        reversed[1]=flat;
        require(adjacentAgreement(average,reversed)==0.);
        reversed[1]=flat.row(0);
        expectInvalid([&]{adjacentAgreement(average,reversed);});
        std::vector<SharpView> output{{path[1],0.,1.6,.90,5}};
        expectInvalid([&]{applyMotionDetail(average,path,-1,output,checked);});
        expectInvalid([&]{applyMotionDetail(average,path,2,output,checked);});
        require(applyMotionDetail(average,path,0,output,checked));
        require(output.front().hypothesis==5);
        require(std::abs(output.front().support-motionAgreement(average,checked))<1e-6);
        require(cv::norm(checked[1],output.front().image,cv::NORM_INF)==0.);
        const auto prior=output;
        auto broken=path;
        broken[0]=flat;
        std::vector<SharpView> single{{path[1],.97,1.8,0.,1}};
        require(!applyMotionDetail(average,broken,0,single,checked));
        require(single.size()==1 && single.front().hypothesis==1);
        require(cv::norm(checked[0],path[0],cv::NORM_INF)==0.);
        output.push_back(prior.front());
        expectInvalid([&]{applyMotionDetail(average,path,0,output,checked);});
        broken[0]=flat.row(0);
        expectInvalid([&]{applyMotionDetail(average,broken,0,single,checked);});
    }
    require(motionAgreement(average, path) >= .90);
    std::reverse(path.begin(), path.end());
    require(motionAgreement(average, path) >= .90);
    std::swap(path[0], path[1]);
    require(motionAgreement(average, path) == 0.);
    std::swap(path[0], path[1]);
    path[0] = flat;
    require(motionAgreement(average, path) == 0.);
    path[0] = flat.row(0);
    expectInvalid([&] { motionAgreement(average, path); });
    SharpView detail{texture};
    require(assessDirectional(observed,detail));
    require(detail.replay > .98 && detail.support > .98);
    cv::flip(texture,detail.image,1);
    require(!assessDirectional(observed,detail));
    require(selectReflectance(flat, {flat,flat}).empty());
    expectInvalid([&] { selectReflectance(flat, {flat,cv::Mat()}); });
    expectInvalid([&] { selectReflectance(flat.row(0), {flat,flat}); });
    cv::Mat sample(512, 512, CV_8UC3);
    for (int i = 0; i < sample.cols; ++i) {
        const double y = 119. + 15.*std::sin(.16*i) + 5.*std::sin(.58*i);
        sample.col(i).setTo(cv::Scalar::all(y));
    }
    const auto before = sample.clone();
    expectInvalid([&] { lineEstimate(flat.row(1)); });
    expectInvalid([&] { lineView(flat, cv::Mat()); });
    require(lineView(flat, lineEstimate(flat)).image.empty());
    SharpView replacement{sample,.96,2.7,.95,141};
    std::vector<SharpView> lineSet;
    retainLine(lineSet,replacement);
    require(lineSet.size()==1 && lineSet.front().hypothesis==141);
    for (const SharpView& saved : std::vector<SharpView>{
        {sample,.96,2.6,.95,121}, {sample,.96,2.8,.95,101},
        {sample,.99,2.6,.95,101}, {sample,.96,2.6,.98,101}}) {
        lineSet={saved};
        retainLine(lineSet,replacement);
        require(lineSet.size()==1 && lineSet.front().hypothesis==saved.hypothesis);
    }
    lineSet={SharpView{sample,.97,2.4,.96,101}};
    retainLine(lineSet,replacement);
    require(lineSet.size()==1 && lineSet.front().hypothesis==141);
    lineSet.assign(2,SharpView{sample,.97,2.4,.96,101});
    retainLine(lineSet,replacement);
    require(lineSet.size()==2 && lineSet[0].hypothesis==101 && lineSet[1].hypothesis==101);
    expectInvalid([&] { supportedDetails(flat.row(0),{}); });
    expectInvalid([&] { supportedDetails(flat,{SharpView{}}); });
    expectInvalid([&] { supportedDetails(flat,std::vector<SharpView>(5,SharpView{flat})); });
    expectInvalid([&] { supportedDetails(flat,{SharpView{flat,.91,2.,.91,291}}); });
    require(supportedDetails(flat,{}).empty());
    expectInvalid([&] { supportedDetails(flat,{SharpView{flat,.92,2.,.93,491}},true); });
    require(supportedDetails(flat,{},true).empty());
    ov::InferRequest unused;
    expectInvalid([&] { shutterDetails(flat.row(0),{},unused); });
    expectInvalid([&] { shutterDetails(flat,{SharpView{}},unused); });
    expectInvalid([&] { shutterDetails(flat,{SharpView{flat,.90,2.,.95,891}},unused); });
    expectInvalid([&] { shutterDetails(flat,std::vector<SharpView>(5,SharpView{flat}),unused); });
    require(shutterDetails(flat,{},unused).empty());
    const auto same=shutterDetails(sample,{replacement,replacement},unused);
    require(same.size()==2 && same[1].image.data==sample.data);
    const auto regionalSingle=supportedDetails(sample,{replacement},true);
    require(regionalSingle.size()==1 && regionalSingle[0].hypothesis==141);
    const auto regionalFlat=supportedDetails(flat,{SharpView{flat},SharpView{flat}},true);
    require(regionalFlat.size()==2 && regionalFlat[1].image.data==flat.data);
    const auto singleView=supportedDetails(sample,{replacement});
    require(singleView.size()==1 && singleView.front().image.data==sample.data);
    const auto unchanged=supportedDetails(flat,{SharpView{flat},SharpView{flat}});
    require(unchanged.size()==2 && unchanged.front().image.data==flat.data);
    const auto line = lineEstimate(sample);
    require(line.size()==sample.size() && line.type()==sample.type());
    require(cv::norm(line, lineEstimate(sample), cv::NORM_INF)==0.);
    require(cv::norm(line.row(0), sample.row(0), cv::NORM_INF)==0.);
    const auto result = selectReflectance(sample, {sample,sample});
    require(result.size() == 1 && result.front().hypothesis == 61);
    require(cv::norm(sample, before, cv::NORM_INF) == 0.);
    expectInvalid([&] { finishTrajectory(flat,{flat},{flat}); });
    expectInvalid([&] { finishTrajectory(flat,{flat,flat},{flat}); });
    expectInvalid([&] { finishTrajectory(flat,{flat,flat},{flat,cv::Mat()}); });
    require(finishTrajectory(flat,{flat,flat},{flat,flat}).empty());
    const auto paired = finishTrajectory(sample,{sample,sample},{sample,sample});
    require(paired.size()==1 && paired.front().hypothesis==91 && paired.front().replay>.98);
    expectInvalid([&] { combineTrajectory(flat,{},{}); });
    expectInvalid([&] { combineTrajectory(flat,{flat,flat,flat,flat,flat},{}); });
    expectInvalid([&] { combineTrajectory(flat,{flat},{{cv::Mat()}}); });
    require(combineTrajectory(sample,{sample},{}).empty());
    require(combineTrajectory(flat,{flat},{{flat}}).empty());
    const auto combined = combineTrajectory(sample,{sample,sample},paired);
    require(combined.size()==1 && combined[0].hypothesis==101 && combined[0].replay>.98);
    require(cv::norm(sample, before, cv::NORM_INF) == 0.);
    require(selectComponents(flat,{},flat,flat).empty());
    expectInvalid([&] { selectComponents(flat,{},flat,cv::Mat()); });
    const auto single = selectComponents(sample,{},sample,sample);
    require(single.size() == 1 && single[0].hypothesis == 81);
    require(selectComponents(sample,single,sample,sample).size() == 1);
    auto conflict = single;
    conflict.front().hypothesis = 61;
    require(selectComponents(sample,conflict,sample,sample)[0].hypothesis == 61);
    conflict.front().replay -= .02;
    require(selectComponents(sample,conflict,sample,sample)[0].hypothesis == 81);
    require(mergeComponent(sample,conflict,single.front())[0].hypothesis == 61);
    conflict.front().support -= .05;
    require(mergeComponent(sample,conflict,single.front())[0].hypothesis == 81);
    const auto keep = mergeComponent(sample,{conflict.front(),conflict.front()},single.front());
    require(keep.size()==2 && keep[0].hypothesis==61 && keep[1].hypothesis==61);
    expectInvalid([&] { mergeComponent(sample,std::vector<SharpView>(5),single.front()); });
    expectInvalid([&] { mergeComponent(sample,{},{}); });
    require(mergeComponent(flat,{},SharpView{flat}).empty());
    conflict.front().detail = 2.1*single.front().detail;
    require(mergeComponent(sample,conflict,single.front())[0].hypothesis == 61);
    require(selectComponents(sample,conflict,sample,sample)[0].hypothesis == 61);
    require(cv::norm(sample,before,cv::NORM_INF) == 0.);
}

static void checkMotionGuide() {
    const cv::Mat flat(512, 512, CV_8UC3, cv::Scalar(22, 75, 138));
    expectInvalid([&] { motionInput(flat, 0.); });
    const auto blank = motionInput(flat);
    require(blank.pixels.size() == cv::Size(256,256) && blank.pixels.type() == CV_32FC3);
    require(cv::norm(motionGuide(motionResidual(flat, blank, blank.pixels)), flat, cv::NORM_INF) == 0.);
    expectInvalid([&] { motionInput(flat.rowRange(0, 500)); });
    expectInvalid([&] { motionResidual(flat, blank, flat); });
    cv::Mat bad = blank.pixels.clone();
    bad.at<cv::Vec3f>(0,0)[1] = std::numeric_limits<float>::quiet_NaN();
    expectInvalid([&] { motionResidual(flat, blank, bad); });
    cv::Mat stripes = flat.clone();
    for (int i = 0; i < 512; i += 32)
        stripes.rowRange(i, i+16).setTo(cv::Scalar(135, 164, 190));
    const auto along = motionInput(stripes);
    const auto across = motionInput(stripes.t());
    require(along.anisotropy > 10. && across.anisotropy > 10.);
    require(std::abs(along.transform(0,0) - .18) < 1.e-5 && std::abs(across.transform(0,0)) < 1.e-5);
}

static void checkPortraitCrop() {
    using visual::portrait_crop::aligned;
    const auto check = [](bool ok, const char* name) {
        if (!ok)
            throw std::runtime_error(name);
    };
    cv::Mat source(256, 320, CV_8UC3);
    cv::RNG(441).fill(source, cv::RNG::UNIFORM, 0, 256);
    const auto fit = cv::Matx23f(1.25f, 0.f, -28.5f, 0.f, 1.25f, -21.75f);
    const cv::Size size(302, 258);
    for (const int flag : {cv::INTER_LINEAR, cv::INTER_CUBIC}) {
        cv::Mat expected;
        cv::warpAffine(source, expected, fit, size, flag, cv::BORDER_REFLECT_101);
        check(cv::norm(expected, aligned(source, fit, size, flag), cv::NORM_INF) == 0., "Cropped interior changed");
    }
    // The only bright object in this image must not reappear above the frame.
    const cv::Matx23d top(1., 0., 0., 0., 1., 96.);
    cv::Mat marker(256, 320, CV_8UC3, cv::Scalar(25, 58, 90));
    cv::circle(marker, {151, 63}, 10, {240, 240, 240}, -1);
    const auto extended = aligned(marker, top, {320, 352});
    check(cv::norm(marker, extended.rowRange(96, 352), cv::NORM_INF) == 0., "Visible area changed");
    double maximum = 0.;
    cv::minMaxLoc(extended.rowRange(0, 96).reshape(1), nullptr, &maximum);
    check(maximum < 125., "Reflected mark in padding");
    const auto rotation = cv::getRotationMatrix2D({160.f, 128.f}, -17., .86);
    cv::Mat expected;
    cv::warpAffine(source, expected, rotation, {321, 257}, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    cv::Mat support(source.size(), CV_8U, cv::Scalar(255)), valid;
    cv::warpAffine(support, valid, rotation, expected.size(), cv::INTER_LINEAR);
    check(cv::norm(expected, aligned(source, rotation, expected.size()), cv::NORM_INF, valid == 255) == 0., "Rotated support changed");
    const cv::Mat uniform(source.size(), CV_8UC3, cv::Scalar(21, 47, 103));
    const auto filled = aligned(uniform, rotation, expected.size());
    check(cv::norm(filled, cv::Mat(filled.size(), filled.type(), cv::Scalar(21, 47, 103)), cv::NORM_INF) == 0., "Constant color changed");
    expectInvalid([&] { aligned(source, cv::Matx23d::zeros(), size); });
    expectInvalid([&] { aligned(source, cv::Matx23d(1., 0., 500., 0., 1., 0.), size); });
}

static void checkFittedViews() {
    cv::Mat textured(512, 512, CV_8UC3);
    cv::RNG(756).fill(textured, cv::RNG::UNIFORM, 10, 246);
    cv::GaussianBlur(textured, textured, {}, 1.);
    auto identical = fitPortrait(textured, textured);
    require(cv::norm(textured, identical, cv::NORM_INF) <= 1.);
    const auto one = selectFitted(textured, {identical, identical});
    require(one.size() == 1 && one[0].hypothesis == 0 && one[0].replay > .999);
    cv::Mat emptySignal(512, 512, CV_8UC3, cv::Scalar::all(115));
    require(selectFitted(emptySignal, {emptySignal, emptySignal}).empty());
    const auto y = cv::Mat(512,512,CV_32F,cv::Scalar(80.));
    const auto constant = gradientCorrections(y, y);
    for (const auto& d : constant)
        require(cv::norm(d, cv::NORM_INF) < 1.e-4);
    cv::Mat a, line;
    cv::cvtColor(textured, line, cv::COLOR_BGR2GRAY);
    line.convertTo(a, CV_32F);
    const auto adjusted = gradientCorrections(a, y);
    for (const auto& d : adjusted) {
        require(cv::checkRange(d) && std::abs(cv::mean(d)[0]) < 1.e-4);
        require(cv::norm(d, cv::NORM_INF) > .01);
    }
    const auto turned = gradientCorrections(a.t(), y);
    for (int i = 0; i < 2; ++i)
        require(cv::norm(turned[i], adjusted[i].t(), cv::NORM_INF) < .002);
    expectInvalid([&] { gradientCorrections(textured, y); });
    expectInvalid([&] { gradientCorrections(y.row(0), y); });
    auto badPlane = y.clone();
    badPlane.at<float>(256,256) = std::numeric_limits<float>::quiet_NaN();
    expectInvalid([&] { gradientCorrections(y, badPlane); });
    SharpView originalView{identical};
    originalView.hypothesis = 1;
    auto otherView = originalView;
    otherView.hypothesis = 2;
    const auto kept = refineGradientPair(textured, identical, {originalView, otherView});
    require(kept.size() == 2 && kept[0].hypothesis == 1 && kept[1].hypothesis == 2);
    require(refineGradientPair(textured, identical, {originalView}).size() == 1);
    const auto observed = textured.clone();
    const auto lighting = lightCandidates(textured, {textured, textured});
    require(lighting.size() == 1 && lighting.front().hypothesis == 0);
    require(lighting.front().replay > .99 && lighting.front().support > .99);
    require(cv::norm(textured, observed, cv::NORM_INF) == 0.);
    require(cv::norm(lighting.front().image.row(0), observed.row(0), cv::NORM_INF) == 0.);
    require(lightCandidates(emptySignal, {emptySignal}).empty());
    expectInvalid([&] { lightCandidates(emptySignal, {}); });
    expectInvalid([&] { lightCandidates(textured, {textured.col(0)}); });
    expectInvalid([&] { lightCandidates(textured, {textured, textured, textured, textured}); });
    require(edgeCandidates(emptySignal, {emptySignal}, emptySignal).empty());
    expectInvalid([&] { edgeCandidates(textured, {}, identical); });
    expectInvalid([&] { edgeCandidates(textured, {cv::Mat()}, identical); });
    const auto alternative = selectFitted(textured, {emptySignal, identical});
    require(alternative.size() == 1 && alternative.front().hypothesis == 1);
    const auto calibrated = fitPortrait(textured, identical, true);
    require(calibrated.size() == textured.size() && calibrated.type() == CV_8UC3);
    require(cv::norm(calibrated.row(0), textured.row(0), cv::NORM_INF) == 0.);
    require(cv::norm(emptySignal, fitPortrait(emptySignal, emptySignal, true), cv::NORM_INF) == 0.);
    for (bool conservative : {false, true}) {
        auto p = edgePortrait(textured, textured, identical, conservative);
        require(p.size() == textured.size() && p.type() == CV_8UC3);
        require(cv::norm(p.row(0), textured.row(0), cv::NORM_INF) == 0.);
        require(cv::norm(emptySignal, edgePortrait(emptySignal, emptySignal, emptySignal, conservative), cv::NORM_INF) == 0.);
        expectInvalid([&] { edgePortrait(emptySignal, cv::Mat(), emptySignal, conservative); });
        expectInvalid([&] { edgePortrait(emptySignal, emptySignal, cv::Mat(), conservative); });
    }
    cv::Mat red(512,512,CV_8UC3,cv::Scalar(15,20,105));
    require(!inEdgeDomain(red));
    require(inEdgeDomain(emptySignal));
    require(!inEdgeDomain(cv::Mat(512, 512, CV_8UC3, cv::Scalar::all(180))));
    expectInvalid([&] { inEdgeDomain(cv::Mat()); });
    auto neutral = fitPortrait(red, red, true);
    require(cv::mean(neutral)[0] > 50.);
    expectInvalid([&] { fitPortrait(cv::Mat(), textured, true); });
    expectInvalid([&] { fitPortrait(textured, cv::Mat(), true); });
    expectInvalid([&] { fitPortrait(textured, cv::Mat()); });
    expectInvalid([&] { selectFitted(textured, {identical, cv::Mat()}); });
}

int main() {
    try {
        cv::setNumThreads(1);
        {
            const auto plain=cv::Mat(512,512,CV_8UC3,cv::Scalar::all(128));
            expectInvalid([&]{featureAnchors(plain,plain,cv::Mat());});
            expectInvalid([&]{featureAnchors(plain,plain.col(0),plain);});
            expectInvalid([&]{featureAnchors(cv::Mat::zeros(512,512,CV_32F),plain,plain);});
            require(featureAnchors(plain,plain,plain).empty());
            auto unexpected=[]()->cv::Mat{throw std::logic_error("Unexpected second decode");};
            expectInvalid([&]{residualPortraits(plain,plain.col(0),unexpected);});
            expectInvalid([&]{residualPortraits(plain.row(0),plain,unexpected);});
            require(residualPortraits(plain,plain,unexpected).empty());
            cv::Mat texture(512,512,CV_8U);
            cv::RNG random(814u);
            random.fill(texture,cv::RNG::NORMAL,128.,27.);
            cv::GaussianBlur(texture,texture,{},1.);
            cv::Mat aligned;
            cv::cvtColor(texture,aligned,cv::COLOR_GRAY2BGR);
            const auto before=aligned.clone();
            const auto views=featureAnchors(aligned,aligned,aligned);
            require(views.size()==1 && views[0].hypothesis==0);
            require(views[0].replay>.999 && views[0].detail>=1.6);
            const auto residual=residualPortraits(aligned,aligned,[&]{return aligned;});
            require(residual.size()==1 && residual.front().hypothesis==2);
            // The same guide twice cannot be two hypotheses, even if a
            // correction is attempted. Exercise the deferred decoder and
            // its validation separately from the early return above.
            cv::Mat bars=plain.clone(),perturbed=plain.clone();
            for(int y=0;y<512;y++)for(int x=0;x<512;x++){
                const int v=128+cvRound(36.*std::sin(.29*x));
                bars.at<cv::Vec3b>(y,x)=cv::Vec3b::all(static_cast<uchar>(v));
                perturbed.at<cv::Vec3b>(y,x)=cv::Vec3b::all(static_cast<uchar>(v+cvRound(13.*std::sin(.29*y))));
            }
            int calls=0;
            auto same=residualPortraits(bars,perturbed,[&]{++calls;return perturbed;});
            require(calls==1 && same.size()==1 && same.front().hypothesis==0);
            expectInvalid([&]{residualPortraits(bars,perturbed,[]{return cv::Mat();});});
            require(cv::norm(aligned,before,cv::NORM_INF)==0);
        }
        {
            const cv::Mat raw(512,512,CV_8UC3,cv::Scalar(64,74,187));
            const auto plain=expressionGuide(raw,0), opened=expressionGuide(raw,1), narrow=expressionGuide(raw,2);
            require(plain.size()==raw.size() && plain.type()==raw.type());
            require(cv::norm(plain,expressionGuide(raw,0),cv::NORM_INF)==0);
            require(cv::norm(opened,narrow,cv::NORM_INF)>20);
            require(cv::norm(opened.row(40),plain.row(40),cv::NORM_INF)==0);
            expectInvalid([&]{expressionGuide(raw,3);});
            expectInvalid([&]{expressionGuide(cv::Mat(),0);});
            require(cv::norm(raw,anchorExposure(raw,raw,7.),cv::NORM_INF)==0);
            require(cv::norm(raw,fusePhaseDetail(raw,plain),cv::NORM_INF)==0);
            expectInvalid([&]{fusePhaseDetail(raw,cv::Mat());});
            expectInvalid([&]{fusePhaseDetail(raw.row(2),opened);});
            expectInvalid([&]{phaseTexture(raw,cv::Mat());});
            expectInvalid([&]{phaseTexture(raw.row(0),opened);});
            require(cv::norm(raw,phaseTexture(raw,plain),cv::NORM_INF)==0.);
            require(cv::norm(plain,phaseTexture(plain,opened),cv::NORM_INF)==0.);
            expectInvalid([&]{projectAppearance(raw,cv::Mat());});
            expectInvalid([&]{projectMotion(raw,{},{raw},{});});
            require(cv::norm(raw,projectAppearance(raw,raw),cv::NORM_INF)==0.);
            const auto fit=projectAppearance(opened,narrow);
            require(cv::norm(fit,opened,cv::NORM_INF)>0. && cv::norm(fit,opened,cv::NORM_INF)<=72.);
            require(cv::norm(fit,projectAppearance(opened,narrow),cv::NORM_INF)==0.);
            const auto rendered=phaseTexture(opened,narrow);
            require(cv::norm(rendered,opened,cv::NORM_INF)>0. && cv::norm(rendered,opened,cv::NORM_INF)<=34.);
            require(cv::norm(rendered,phaseTexture(opened,narrow),cv::NORM_INF)==0.);
            const auto combined=fusePhaseDetail(raw,opened);
            require(combined.type()==raw.type() && combined.size()==raw.size());
            require(cv::norm(combined,raw,cv::NORM_INF)>1. && cv::norm(combined,raw,cv::NORM_INF)<=48.);
            require(cv::norm(combined,fusePhaseDetail(raw,opened),cv::NORM_INF)==0.);
            require(retainsFeatureTexture(opened,opened));
            require(!retainsFeatureTexture(raw,opened));
            auto covered=opened.clone();
            covered(cv::Rect(142,205,100,72)).setTo(cv::Scalar::all(140));
            require(!retainsFeatureTexture(covered,opened));
            const auto local=restoreLocalTexture(covered,opened,{opened});
            require(cv::norm(local,covered,cv::NORM_INF)>1.);
            require(cv::norm(local.colRange(260,512),covered.colRange(260,512),cv::NORM_INF)==0.);
            require(cv::norm(opened,restoreLocalTexture(opened,narrow,{opened}),cv::NORM_INF)==0.);
            expectInvalid([&]{restoreLocalTexture(covered,opened,{covered.row(0)});});
            expectInvalid([&]{retainsFeatureTexture(raw,raw.row(0));});
            expectInvalid([&]{resolveTexture(raw,{},{raw},{opened});});
            expectInvalid([&]{resolveTexture(raw,{},{raw,raw,raw},{opened,opened,cv::Mat()});});
            const auto observed = conditionedGuide(raw,raw);
            require(observed.size()==raw.size() && observed.type()==raw.type());
            require(cv::norm(observed.row(0),observed.row(240),cv::NORM_INF)==0);
            cv::Mat predicted = raw.clone();
            predicted(cv::Rect(174,237,32,7)).setTo(cv::Scalar::all(0));
            const auto guided = conditionedGuide(raw,predicted);
            require(cv::norm(observed,guided,cv::NORM_INF)>10);
            require(cv::norm(observed.row(30),guided.row(30),cv::NORM_INF)==0);
            require(cv::norm(guided,conditionedGuide(raw,predicted,true),cv::NORM_INF)==0);
            cv::Mat glare=raw.clone();
            glare(cv::Rect(151,227,13,12)).setTo(cv::Scalar::all(240));
            const auto copy=glare.clone();
            const auto bright=conditionedGuide(glare,glare);
            const auto dimmed=conditionedGuide(glare,glare,true);
            expectInvalid([&]{diffusePortrait(glare.col(2));});
            require(cv::norm(diffusePortrait(raw),raw,cv::NORM_INF)==0.);
            bool compact=false;
            require(cv::norm(diffusePortrait(glare,&compact),raw,cv::NORM_INF)<=2. && compact);
            cv::Mat broad=raw.clone();
            broad(cv::Rect(151,227,60,14)).setTo(cv::Scalar::all(255));
            require(cv::norm(diffusePortrait(broad,&compact),broad,cv::NORM_INF)==0. && !compact);
            cv::Mat shaded=raw.clone();
            shaded(cv::Rect(151,227,110,20)).setTo(cv::Scalar(1,2,20));
            require(diffusePortrait(shaded).at<cv::Vec3b>(237,200)[0]>10);
            std::vector<SharpView> highlights;
            expectInvalid([&]{retainHighlight(glare,glare.row(0),highlights);});
            expectInvalid([&]{retainHighlight(glare.row(0),glare,highlights);});
            require(!retainHighlight(raw,raw,highlights) && highlights.empty());
            cv::Mat signal(512,512,CV_8U);
            for (int y=0;y<signal.rows;++y)
                for (int x=0;x<signal.cols;++x)
                    signal.at<uchar>(y,x)=cv::saturate_cast<uchar>(
                        120.+25.*std::sin(x*.19)+22.*std::cos(y*.22)+10.*std::sin((x+y)*.55));
            cv::Mat textured;
            cv::cvtColor(signal,textured,cv::COLOR_GRAY2BGR);
            const auto highlightCopy=textured.clone();
            require(retainHighlight(textured,textured,highlights));
            require(highlights.size()==1 && highlights.front().hypothesis==60);
            cv::Mat hidden;
            expectInvalid([&]{reflectedObservation(glare.row(0),hidden);});
            const auto estimate=reflectedObservation(glare,hidden);
            require(!estimate.empty() && cv::countNonZero(hidden)>0);
            require(cv::norm(estimate,glare,cv::NORM_INF,hidden==0)==0.);
            require(cv::norm(estimate,raw,cv::NORM_INF)<5.);
            expectInvalid([&]{visibleAgreement(textured,textured,glare);});
            require(visibleAgreement(raw,raw,hidden)==0.);
            require(visibleAgreement(textured,textured,hidden)>.999);
            cv::Mat changed=textured.clone();
            changed.setTo(cv::Scalar::all(255),hidden);
            require(visibleAgreement(textured,changed,hidden)>.999);
            require(visibleAgreement(changed,textured,hidden)>.999);
            require(visibleAgreement(textured,255-textured,hidden)==0.);
            require(visibleAgreement(textured,textured,cv::Mat(512,512,CV_8U,cv::Scalar(255)))==0.);
            std::vector<SharpView> layers;
            require(retainLayer(textured,hidden,highlights.front(),layers));
            require(layers.size()==1 && layers.front().hypothesis==61);
            require(!retainLayer(textured,hidden,highlights.front(),layers));
            require(!retainHighlight(textured,textured,layers));
            layers.clear();
            require(!retainLayer(255-textured,hidden,highlights.front(),layers));
            require(reflectedObservation(raw,hidden).empty() && hidden.empty());
            auto single=highlights.front();
            single.hypothesis=32;
            require(!preferVisibleDetail(single,highlights.front()));
            single.replay-=.005;
            require(!preferVisibleDetail(single,highlights.front()));
            single.detail-=.1;
            auto poor=highlights.front();
            poor.support=.5;
            require(!preferVisibleDetail(single,poor));
            require(preferVisibleDetail(single,highlights.front()) && single.hypothesis==62);
            require(!preferVisibleDetail(single,highlights.front()));
            const auto photometric=highlights.front().image.clone();
            require(!retainHighlight(textured,textured,highlights));
            highlights.front().hypothesis=41;
            require(!retainHighlight(textured,textured,highlights));
            require(highlights.size()==1 && cv::norm(highlights.front().image,photometric,cv::NORM_INF)==0);
            highlights.resize(8);
            require(!retainHighlight(textured,textured,highlights) && highlights.size()==8);
            require(cv::norm(textured,highlightCopy,cv::NORM_INF)==0);
            require(cv::norm(glare,copy,cv::NORM_INF)==0);
            require(cv::mean(dimmed(cv::Rect(153,229,8,8)))[0]<cv::mean(bright(cv::Rect(153,229,8,8)))[0]-10.);
            require(cv::norm(bright.row(50),dimmed.row(50),cv::NORM_INF)==0);
            expectInvalid([&]{conditionedGuide(raw,cv::Mat());});
            expectInvalid([&]{conditionedGuide(raw.row(0),predicted);});
            expectInvalid([&]{anchorExposure(raw,opened,1.);});
            expectInvalid([&]{anchorExposure(raw,cv::Mat(),7.);});
            FacePoints p{};
            require(!reliableExpressionPose(p,p));
            for (int i=0;i<8;++i) {
                p[60+i]={192,240}; p[68+i]={320,240}; p[88+i]={256,371};
            }
            for (int i=76;i<88;++i) p[i]={256,373};
            p[60].x-=25; p[64].x+=25; p[68].x-=25; p[72].x+=25;
            p[76].x-=48; p[82].x+=48; p[54]={259,301};
            require(reliableExpressionPose(p,p));
            expectInvalid([&]{expressionWeights(FacePoints{},8);});
            expectInvalid([&]{expressionWeights(p,12);});
            {
                cv::Mat draft(512,512,CV_8UC3,cv::Scalar::all(255));
                cv::Mat original(512,512,CV_8UC3,cv::Scalar::all(0));
                expectInvalid([&]{sampleBorder(draft,original.row(0));});
                expectInvalid([&]{completeSamples(original,PhaseTrace{},{},{},false);});
                const auto fixed=sampleBorder(draft,original);
                require(fixed.at<cv::Vec3b>(32,200)[0]==0);
                require(fixed.at<cv::Vec3b>(200,511-44)[1]==128);
                require(fixed.at<cv::Vec3b>(56,56)[2]==255);
                require(cv::norm(fixed(cv::Rect(56,56,400,400)),cv::NORM_L1)==400.*400.*3.*255.);
                require(draft.at<cv::Vec3b>(0,0)[0]==255);
            }
            for (int side : {8,16,32,64,128,256,512}) {
                const auto mask=expressionWeights(p,side);
                require(mask.size()==cv::Size(side,side) && mask.type()==CV_32F && mask.isContinuous());
                require(cv::checkRange(mask,true,nullptr,0.,1.00001));
                require(mask.at<float>(side/4,side/2)==0.f && mask.at<float>(side*3/4,side/2)==1.f);
                require(mask.at<float>(side/2,side/2)<=mask.at<float>(side*5/8,side/2));
            }
            auto other=p;
            other[82].y+=17;
            require(!reliableExpressionPose(p,other));
            other=p;
            other[54].x=182;
            require(!reliableExpressionPose(other,other));
            other=p;
            other[60].x=std::numeric_limits<double>::quiet_NaN();
            require(!reliableExpressionPose(other,p));
        }
        checkObservationWindow();
        checkReflectance();
        checkMotionGuide();
        checkPortraitCrop();
        checkFittedViews();
        Changes offsets;
        for (auto& field : offsets)
            field = cv::Mat::zeros(192, 192, CV_32F);
        cv::Mat flat(512, 512, CV_8UC3, cv::Scalar(41, 90, 170));
        {
            ComponentTrack track{flat.clone(), cv::Mat::zeros(flat.size(), CV_32F)};
            const auto views = exposureStates(flat,offsets,track);
            require(views.size() == 1 && cv::norm(views[0],flat,cv::NORM_INF)==0.);
            expectInvalid([&] { exposureStates(flat,offsets,{flat,track.drift.row(0)}); });
            expectInvalid([&] { exposureStates(flat,offsets,{flat,flat}); });
            track.drift.at<float>(90,120) = std::numeric_limits<float>::quiet_NaN();
            expectInvalid([&] { exposureStates(flat,offsets,track); });
        }

        {
            expectInvalid([&] { localAppearanceResiduals(flat, flat.col(0)); });
            expectInvalid([&] { localAppearanceResiduals(offsets[0], flat); });
            for (double v : localAppearanceResiduals(flat, flat))
                require(v == 0.);
            cv::RNG rng(753);
            cv::Mat pattern(flat.size(), flat.type()), independent(flat.size(), flat.type());
            rng.fill(pattern, cv::RNG::UNIFORM, 0, 255);
            rng.fill(independent, cv::RNG::UNIFORM, 0, 255);
            auto shifted = flat.clone();
            pattern(cv::Rect(0, 0, 500, 497)).copyTo(shifted(cv::Rect(12, 15, 500, 497)));
            for (double v : localAppearanceResiduals(pattern, shifted))
                require(v < 1.e-4);
            // The upper and lower face move in opposite directions.
            // One global translation cannot explain both displacements.
            auto opposed = pattern.clone();
            pattern(cv::Rect(0, 0, 500, 285)).copyTo(opposed(cv::Rect(12, 0, 500, 285)));
            pattern(cv::Rect(12, 285, 500, 227)).copyTo(opposed(cv::Rect(0, 285, 500, 227)));
            std::array<double, 4> changes{};
            require(!changedRegions(pattern, opposed, changes));
            require(changedRegions(pattern, independent, changes));
            require(!differentShutterViews(pattern, opposed));
            require(differentShutterViews(pattern, independent));
            require(differentShutterViews(independent, pattern));
            const auto triple = representativePhases({SharpView{pattern}, SharpView{opposed}, SharpView{pattern}});
            require(triple.size() == 1 && triple[0].image.data == pattern.data);
            const auto duo = representativePhases({SharpView{pattern}, SharpView{independent}, SharpView{pattern}});
            require(duo.size() == 2 && duo[0].image.data == pattern.data && duo[1].image.data == independent.data);
            auto forward = localAppearanceResiduals(pattern, independent);
            const auto reverse = localAppearanceResiduals(independent, pattern);
            for (size_t i = 0; i < forward.size(); ++i)
                require(forward[i] > .25 && forward[i] <= 1. && forward[i] == reverse[i]);
        }

        expectInvalid([&] { motionAxes(flat.col(0)); });
        expectInvalid([&] { motionAxes(offsets[0]); });
        for (const auto& axis : motionAxes(flat))
            require(axis.strength == 0. && axis.extentPixels == 0.);
        auto axisStripes = flat.clone();
        for (int x = 0; x < axisStripes.cols; ++x)
            axisStripes.col(x).setTo(cv::Scalar::all(128. + 65. * std::cos(.25 * x)));
        const auto vertical = motionAxes(axisStripes);
        const auto horizontal = motionAxes(axisStripes.t());
        for (size_t i = 0; i < vertical.size(); ++i) {
            require(vertical[i].strength > .01 && horizontal[i].strength > .01);
            require(std::abs(std::cos(vertical[i].radians - horizontal[i].radians)) < .01);
            require(std::isfinite(vertical[i].extentPixels) && vertical[i].extentPixels >= 0.);
        }
        expectInvalid([&] { transportExposure(flat, {}); });
        expectInvalid([&] { transportExposure(flat, {flat, flat, flat}); });
        expectInvalid([&] { transportExposure(flat, {offsets[0]}); });
        require(transportExposure(axisStripes, {flat}).front().data == flat.data);
        require(transportExposure(axisStripes, {flat, flat}).back().data == flat.data);
        expectInvalid([&] { calibrateExposure(flat, {}); });
        expectInvalid([&] { calibrateExposure(flat, {flat, flat, flat}); });
        expectInvalid([&] { calibrateExposure(flat, {flat.col(0)}); });
        expectInvalid([&] { calibrateExposure(offsets[0], {flat}); });
        require(cv::norm(calibrateExposure(flat, {flat})[0], flat, cv::NORM_INF) == 0.);
        // Coarse stripes keep their contrast, fine ones lose too much
        // energy in the fitted response and must fall back without changes.
        auto stripes = flat.clone();
        for (double frequency : {.3, .7}) {
            for (int x = 0; x < stripes.cols; ++x)
                stripes.col(x).setTo(cv::Scalar::all(110. + 10. * std::sin(frequency * x)));
            auto result = calibrateExposure(stripes, {stripes});
            const auto difference = cv::norm(stripes, result.at(0), cv::NORM_INF);
            require(frequency < .5 ? difference > 0. : difference == 0.);
        }
        auto textured = flat.clone();
        cv::RNG generator(747);
        generator.fill(textured, cv::RNG::UNIFORM, 40, 210);
        auto backupInput = textured.clone();
        auto response = calibrateExposure(textured, {textured});
        require(response.size() == 1 && cv::norm(response[0], textured, cv::NORM_INF) <= 28.);
        require(cv::norm(backupInput, textured, cv::NORM_INF) == 0.);
        auto same = calibrateExposure(textured, {textured, textured});
        require(same.size() == 2 && cv::norm(same[0], textured, cv::NORM_INF) == 0.);

        expectInvalid([&] { refineProfiles(flat, flat.col(0), 1.f); });
        expectInvalid([&] { refineProfiles(flat, flat, std::numeric_limits<float>::quiet_NaN()); });
        expectInvalid([&] { refineProfiles(flat, flat, 2.f); });
        require(cv::norm(refineProfiles(flat, flat, 1.f), flat, cv::NORM_INF) == 0.);
        auto ramp = flat.clone();
        for (int col = 0; col < 512; ++col)
            ramp.col(col).setTo(cv::Scalar::all(128.+65.*std::tanh((col-256.)/4.)));
        const auto originalRamp = ramp.clone();
        auto steep = refineProfiles(ramp, ramp, 1.f);
        require(cv::norm(ramp, originalRamp, cv::NORM_INF) == 0.);
        require(cv::norm(refineProfiles(flat, ramp, 0.f), ramp, cv::NORM_INF) == 0.);
        auto level = [](const cv::Mat& pic, int x) { return int(pic.at<cv::Vec3b>(250, x)[1]); };
        require(level(steep, 254) < level(ramp, 254) && level(steep, 258) > level(ramp, 258));
        require(level(steep, 256) == level(ramp, 256));
        require(cv::norm(steep, ramp, cv::NORM_INF) <= 33.);
        auto transposed = refineProfiles(ramp.t(), ramp.t(), 1.f);
        require(cv::norm(steep, transposed.t(), cv::NORM_INF) <= 1.);

        expectInvalid([&] { screenInput(flat.col(1)); });
        require(cv::norm(screenInput(flat), flat, cv::NORM_INF) == 0.);
        auto striped = flat.clone();
        for (int x = 0; x < striped.cols; ++x)
            striped.col(x).setTo(cv::Scalar::all(x % 4 < 2 ? 65 : 175));
        require(cv::norm(screenInput(striped), cv::Mat(striped.size(), striped.type(), cv::Scalar::all(120)), cv::NORM_INF) < 10.);
        expectInvalid([&] { exposureDetail(flat, {flat, flat}, {flat}); });
        require(exposureDetail(flat, {flat}, {flat}).empty());
        ov::InferRequest unused;
        const std::array<float,4> zeroScores{};
        require(contourAdvantage(zeroScores, {1,1,1,-1}, 2., 1.8) == .5);
        require(!contourAdvantage(zeroScores, {10,10,0,0}, 2., 2.));
        require(!contourAdvantage(zeroScores, {1,1,1,1}, 2., 1.79));
        require(!contourAdvantage(zeroScores, {.1f,.1f,.1f,.1f}, 2., 2.));
        require(!contourAdvantage(zeroScores, {99,.1f,.1f,-2}, 2., 2.));
        expectInvalid([&] { contourAdvantage(zeroScores, {NAN,0,0,0}, 2., 2.); });
        std::vector<SharpView> emptyViews;
        std::array<std::array<float,4>,12> scores{};
        expectInvalid([&] { preferCleanModes(flat, emptyViews, {}, unused, scores); });
        expectInvalid([&] { polishPortraits(flat, emptyViews, {}, unused); });
        expectInvalid([&] { polishPortraits(flat.row(0), emptyViews, {}, unused); });
        std::vector<SharpView> duplicates{{flat},{flat}};
        expectInvalid([&] { polishPortraits(flat, duplicates, {}, unused); });
        expectInvalid([&] { focusPortraits(flat, duplicates, {}); });
        expectInvalid([&] { focusTrajectory(flat, {flat,flat,flat,flat.row(0)}); });
        expectInvalid([&] { focusTrajectory(flat.row(0), {flat,flat,flat,flat}); });
        for (const auto& x : focusTrajectory(flat, {flat,ramp,flat,ramp}))
            require(cv::norm(x, flat, cv::NORM_INF)==0. || cv::norm(x,ramp,cv::NORM_INF)==0.);
        for (const auto& x : focusTrajectory(ramp, {ramp,ramp,ramp,ramp}))
            require(cv::norm(x,ramp,cv::NORM_INF)==0.);
        {
            const auto f = focusTrajectory(ramp, {flat,ramp,flat,ramp});
            const auto g = focusTrajectory(ramp, {ramp,flat,ramp,flat});
            require(cv::norm(f[1],ramp,cv::NORM_INF)>0.);
            for (int i=0;i<4;++i) require(cv::norm(f[i],g[3-i],cv::NORM_INF)<=1.);
            require(cv::norm(.5*f[0]+.5*f[1],.5*flat+.5*ramp,cv::NORM_INF)<=1.);
        }
        require(compatibleSet({}, {}).empty());
        require(compatibleSet({0, 0}, {.4, .8}) == std::vector<int>{1});
        require(compatibleSet({0, 0}, {.4, .8}, 1) == std::vector<int>{0});
        require(compatibleSet({0, 4, 2}, {.9, .8, .7}, 1) == std::vector<int>({1, 2}));
        expectInvalid([&] { compatibleSet({0}, {.5}, 2); });
        // The single best image can conflict with a larger compatible set.
        require(compatibleSet({2, 13, 10, 6}, {.99, .9, .8, .7}) == std::vector<int>({1, 2, 3}));
        require(compatibleSet({6, 1, 1}, {.9, .4, .8}) == std::vector<int>({0, 2}));
        require(compatibleSet({2, 1, 8, 4}, {.7, .8, .7, .9}) == std::vector<int>({3, 2}));
        expectInvalid([&] { compatibleSet({2, 0}, {.5, .5}); });
        expectInvalid([&] { compatibleSet({1}, {.1}); });
        expectInvalid([&] { compatibleSet({0}, {std::numeric_limits<double>::quiet_NaN()}); });
        expectInvalid([&] { compatibleSet(std::vector<unsigned>(16), std::vector<double>(16)); });
        expectInvalid([&] { sharpCover(flat, {}, unused); });
        expectInvalid([&] { sharpCover(flat, {{flat}, {flat.row(0)}}, unused); });
        require(sharpCover(flat, {{flat}, {flat}}, unused).empty());
        expectInvalid([&] { selectSharp(flat, {}, unused); });
        expectInvalid([&] { selectSharp(flat, {flat, flat}, unused); });
        expectInvalid([&] { selectSharp(flat, {flat.col(1)}, unused); });
        require(selectSharp(flat, {flat}, unused).empty());
        expectInvalid([&] { projectedViews(flat, {}, {}, unused); });
        expectInvalid([&] { projectedViews(flat, {flat, flat}, {flat}, unused); });
        expectInvalid([&] { projectedViews(flat, {flat}, {flat.row(0)}, unused); });
        require(projectedViews(flat, {flat}, {flat}, unused).empty());
        require(projectedViews(flat, {flat}, std::vector<cv::Mat>(5, flat), unused).empty());
        // A brightness offset in the generator must not tint the whole
        // portrait. Two identical endpoints must collapse without landmarks.
        cv::Mat pattern(512, 512, CV_8UC3);
        for (int y = 0; y < pattern.rows; ++y) {
            for (int x = 0; x < pattern.cols; ++x) {
                const int v = 96 + (x / 16 % 2) * 16 + (y / 23 % 2) * 12;
                pattern.at<cv::Vec3b>(y, x) = cv::Vec3b(uchar(v), uchar(v + 6), uchar(v + 10));
            }
        }
        const cv::Mat bright = pattern + cv::Scalar::all(42);
        auto projected = projectedViews(pattern, {pattern, pattern}, std::vector<cv::Mat>(5, bright), unused);
        require(projected.size() == 1 && cv::norm(projected[0].image, pattern, cv::NORM_INF) <= 1.);
        expectInvalid([&] { colorViews(pattern, {pattern}, {}, unused); });
        expectInvalid([&] { colorPortrait(pattern.row(1), bright); });
        require(colorViews(flat, {flat}, {flat}, unused).empty());
        expectInvalid([&] { corroboratedAppearance(flat, flat, flat, flat.row(0)); });
        require(!corroboratedAppearance(pattern, bright, pattern, bright));
        cv::Mat noise(pattern.size(), pattern.type());
        cv::RNG rng(97);
        rng.fill(noise, cv::RNG::UNIFORM, 30, 220);
        auto shifted = noise.clone();
        noise(cv::Rect(0, 0, 504, 506)).copyTo(shifted(cv::Rect(8, 6, 504, 506)));
        require(!corroboratedAppearance(noise, shifted, noise, shifted));
        auto alternate = pattern.clone();
        auto change = [&](cv::Rect r) {
            for (int i = r.y; i < r.br().y; ++i)
                for (int j = r.x; j < r.br().x; ++j)
                    alternate.at<cv::Vec3b>(i, j) += cv::Vec3b::all((i / 4 % 2) * 42);
        };
        change({139, 209, 108, 62});
        require(!corroboratedAppearance(pattern, alternate, pattern, alternate));
        change({181, 336, 150, 74});
        require(corroboratedAppearance(pattern, alternate, pattern, alternate));
        require(!corroboratedAppearance(pattern, alternate, alternate, pattern));
        require(!corroboratedAppearance(pattern, alternate, pattern, pattern));
        const auto supported = projectedViews(pattern, {pattern}, {bright}, unused, true);
        require(supported.size() == 1 && cv::norm(supported.front().image, pattern, cv::NORM_INF) <= 1.);
        const auto tinted = colorPortrait(pattern, bright);
        require(cv::norm(tinted, pattern, cv::NORM_INF) <= 2.);
        require(cv::norm(colorPortrait(flat, flat), flat, cv::NORM_INF) == 0.);
        auto direct = projectedViews(pattern, {pattern, pattern}, {bright, bright}, unused);
        require(direct.size() == 1 && direct.front().hypothesis == projected.front().hypothesis &&
                cv::norm(direct.front().image, projected.front().image, cv::NORM_INF) == 0.);
        expectInvalid([&] { clippedEye(flat.row(0)); });
        require(!clippedEye(cv::Mat::zeros(512, 512, CV_8UC3)));
        for (int x : {165, 291}) {
            cv::Mat eye(512, 512, CV_8UC3, cv::Scalar::all(110));
            eye(cv::Rect(x, 233, 15, 14)).setTo(cv::Scalar::all(0));
            require(!clippedEye(eye));
            eye.setTo(cv::Scalar::all(110));
            eye(cv::Rect(x, 233, 60, 3)).setTo(cv::Scalar::all(0));
            require(!clippedEye(eye));
            eye(cv::Rect(x, 233, 60, 10)).setTo(cv::Scalar::all(3));
            require(clippedEye(eye));
        }
        std::array<double, 4> distances{};
        require(!changedRegions(flat, flat, distances));
        const auto single = bracketViews(flat, offsets);
        const auto staticViews = curvedExposure(flat, offsets);
        const cv::Mat uniform(512, 512, CV_8UC3, cv::Scalar::all(100));
        std::vector<SharpView> alignedViews;
        expectInvalid([&] { appendAlignedView(flat, {}, 131, alignedViews); });
        appendAlignedView(uniform, uniform, 131, alignedViews);
        require(alignedViews.empty());
        alignedViews.resize(4, SharpView{uniform});
        appendAlignedView(uniform, flat, 132, alignedViews);
        require(alignedViews.size() == 4 && alignedViews.front().image.data == uniform.data);
        alignedViews.push_back(SharpView{flat});
        expectInvalid([&] { appendAlignedView(uniform, flat, 133, alignedViews); });
        require(profileViews(uniform, {}).empty());
        expectInvalid([&] { profileViews(uniform.row(0), {}); });
        expectInvalid([&] { profileViews(uniform, {SharpView{cv::Mat()}}); });
        expectInvalid([&] { profileViews(uniform, std::vector<SharpView>(5, SharpView{uniform})); });
        SharpView tintedGuide{flat};
        tintedGuide.hypothesis = 92;
        const auto protectedSet = profileViews(flat, {tintedGuide});
        require(protectedSet.size() == 1 && protectedSet.front().hypothesis == 92);
        SharpView flatView{flat};
        require(!assessStructure(flat, flatView));
        expectInvalid([&] { assessStructure(flat.row(0), flatView); });
        expectInvalid([&] { SharpView invalid; assessStructure(flat, invalid); });
        expectInvalid([&] { StructureBank invalid(std::filesystem::path{}); });
        require(staticViews.size() == 1 && cv::norm(staticViews.front(), flat, cv::NORM_INF) == 0.);
        require(single.size() == 1 && cv::norm(single.front(), flat, cv::NORM_INF) == 0.);
        ov::InferRequest noPhase;
        require(representativePhases({}).empty());
        expectInvalid([&] { representativePhases({SharpView{flat.row(0)}}); });
        expectInvalid([&] { representativePhases(std::vector<SharpView>(9)); });
        expectInvalid([&] { phaseCover(flat.row(0), offsets, noPhase, noPhase); });
        expectInvalid([&] { phaseModes(flat.row(0), offsets, noPhase, noPhase, noPhase); });
        expectInvalid([&] { phaseModes(flat, offsets, noPhase, noPhase, noPhase, nullptr, true); });
        expectInvalid([&] { phasePair(flat.row(0), offsets, noPhase, noPhase); });
        expectInvalid([&] { phasePair(flat.row(0), offsets, noPhase, noPhase, true); });
        expectInvalid([&] { extendMotionAxes(flat.row(0), {}); });
        expectInvalid([&] { extendMotionAxes(flat, {SharpView{}}); });
        expectInvalid([&] { extendMotionAxes(flat, std::vector<SharpView>(5)); });
        require(extendMotionAxes(flat, {}).empty());
        cv::Mat blurStripes = flat.clone();
        for (int i = 0; i < blurStripes.rows; i += 12)
            blurStripes.rowRange(i, std::min(i + 6, blurStripes.rows)).setTo(cv::Scalar::all(220));
        require(weakestPortraitAxis(blurStripes) == 0);
        require(weakestPortraitAxis(blurStripes.t()) == 4);
        PhaseTrace trace;
        expectInvalid([&] { phaseViews(flat, offsets, noPhase, nullptr, PhaseMode::Lights, &trace); });
        std::vector<SharpView> combinedPhases;
        SharpView proposal{flat, .96, 1.7, .95, 91};
        appendPhasePortraits(combinedPhases, {proposal, proposal});
        require(combinedPhases.size() == 1 && combinedPhases[0].hypothesis == 8);
        proposal.hypothesis = 92;
        proposal.replay = .86;
        combinedPhases.clear();
        appendPhasePortraits(combinedPhases, {proposal});
        require(combinedPhases.empty());
        expectInvalid([&] { appendPhasePortraits(combinedPhases, {SharpView{}}); });
        expectInvalid([&] { phaseViews(flat, offsets, noPhase, nullptr, PhaseMode::Supplement); });
        expectInvalid([&] { phaseScales(flat.row(0), offsets, noPhase, noPhase); });
        expectInvalid([&] { phaseViews(flat, offsets, noPhase, nullptr, PhaseMode::Lights); });
        expectInvalid([&] { phaseViews(flat, offsets, noPhase, nullptr, PhaseMode::Reflected); });
        expectInvalid([&] { reflectionGuide(flat.col(0)); });
        const auto flatGuide = reflectionGuide(flat);
        require(flatGuide.type()==CV_8UC3 && flatGuide.size()==flat.size());
        require(cv::norm(flatGuide, cv::NORM_INF) > 0.);
        auto asymmetric = flat.clone();
        asymmetric.setTo(cv::Scalar::all(140));
        asymmetric(cv::Rect(166,225,32,25)).setTo(cv::Scalar::all(255));
        asymmetric(cv::Rect(310,232,44,14)).setTo(cv::Scalar::all(80));
        cv::Mat mirror, reversed;
        cv::flip(asymmetric, mirror, 1);
        cv::flip(reflectionGuide(mirror), reversed, 1);
        const auto guide = reflectionGuide(asymmetric);
        require(cv::norm(reversed, guide, cv::NORM_INF) <= 1.);
        require(guide.at<cv::Vec3b>(237,181)[0] < 245);
        require(!differentFaceShape(asymmetric, asymmetric));
        require(!differentFaceShape(flat, asymmetric));
        expectInvalid([&] { differentFaceShape(flat.col(0), asymmetric); });
        cv::Mat drift;
        const cv::Matx23d move(1., 0., 6., 0., 1., -4.);
        cv::warpAffine(asymmetric, drift, move, asymmetric.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        require(!differentFaceShape(asymmetric, drift));
        cv::Mat changed = asymmetric.clone();
        changed(cv::Rect(135,200,248,80)).setTo(cv::Scalar::all(140));
        changed(cv::Rect(179,215,9,47)).setTo(cv::Scalar::all(245));
        changed(cv::Rect(321,215,9,47)).setTo(cv::Scalar::all(75));
        require(differentFaceShape(asymmetric, changed));
        expectInvalid([&] { phaseViews(flat.col(0), offsets, noPhase); });
        require(motionViews(flat, offsets, true).empty());
        expectInvalid([&] { motionViews(flat.row(0), offsets, true); });
        const auto unchanged = middleView(flat, offsets);
        require(cv::norm(unchanged, flat, cv::NORM_INF) == 0.);
        require(cv::norm(fuseContrast(flat, offsets, unchanged), flat, cv::NORM_INF) == 0.);

        // The observed contour must stay put even when the adjacent wall is bright.
        auto step = flat.clone();
        step.colRange(256, 512).setTo(cv::Scalar(141, 190, 240));
        const auto backup = step.clone();
        offsets[0].setTo(-5.f);
        offsets[3].setTo(5.f);
        const auto center = middleView(step, offsets);
        const auto fused = fuseContrast(step, offsets, center);
        require(fused.size() == step.size() && fused.type() == step.type());
        require(cv::norm(backup, step, cv::NORM_INF) == 0.);
        require(cv::norm(fused, step, cv::NORM_INF) > 0.);
        for (int x = 0; x < 512; ++x)
            require((fused.at<cv::Vec3b>(230, x)[1] < 140) == (x < 256));
        // A reversal leaves the midpoint, energy, and fixed middle view unchanged.
        std::reverse(offsets.begin(), offsets.end());
        require(cv::norm(fuseContrast(step, offsets, center), fused, cv::NORM_INF) == 0.);
        expectInvalid([&] { middleView(step.row(0), offsets); });
        expectInvalid([&] { fuseContrast(step, offsets, flat.col(0)); });
        offsets[1].at<float>(77, 77) = std::numeric_limits<float>::quiet_NaN();
        expectInvalid([&] { middleView(step, offsets); });
        expectInvalid([&] { bracketViews(step, offsets); });
        expectInvalid([&] { curvedExposure(step, offsets); });
        expectInvalid([&] { motionViews(step, offsets, false); });
        expectInvalid([&] { phaseViews(step, offsets, noPhase); });
        expectInvalid([&] { phaseScales(step, offsets, noPhase, noPhase); });
        offsets[1] = cv::Mat::zeros(192, 191, CV_32F);
        expectInvalid([&] { fuseContrast(step, offsets, center); });
        std::cout << "Exposure contrast checks passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
