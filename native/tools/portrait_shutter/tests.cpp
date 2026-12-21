#include "line_inverse.h"
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
using namespace portrait_shutter;

static void require(bool ok) {
    if (!ok) throw std::logic_error("Failed shutter test");
}
template<class F> static void invalid(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::logic_error("Expected rejection");
}

// Independent enumeration. When each output is <=2 and window size <=4,
// each nonnegative input sample is <=9 even at the clipped endpoints.
static int testedRanges=0, testedSums=0;
static void exhaustive(int length) {
    std::map<int,std::vector<int>> feasible;
    for (int j = 0; j < 10000; ++j) {
        int code = 0;
        for (int i = 0; i < 4; ++i) {
            int p = j, n = 0, sum = 0;
            for (int t = 0; t < 4; ++t, p /= 10) {
                if (std::abs(t-i) <= length/2) { sum += p%10; ++n; }
            }
            code = code*10+(sum+n/2)/n;
        }
        feasible[code].push_back(j);
    }
    const Motion m{1,0,length,0.};
    cv::Mat obs(1,4,CV_8UC3), prior(1,4,CV_32FC3,cv::Scalar(240,120,0));
    for (int j = 0; j < 81; ++j) {
        int code = 0, p = j;
        for (int i = 0; i < 4; ++i, p /= 3) {
            code = code*10+p%3;
            obs.at<cv::Vec3b>(0,i) = cv::Vec3b::all(p%3);
        }
        auto restored = project(obs,prior,m);
        require(!restored.empty() == feasible.contains(code));
        if (restored.empty()) continue;
        require(!cv::norm(capture(restored,m),obs,cv::NORM_INF));
        const Candidate seed{m,restored};
        for (int a=0; a<4; ++a) for (int b=a+1; b<=4; ++b) {
            const cv::Rect region(a,0,b-a,1);
            std::set<int> sums;
            for (int sample:feasible.at(code)) {
                int value=0;
                for (int i=0; i<b; ++i, sample/=10)
                    if (i>=a) value+=sample%10;
                sums.insert(value);
            }
            auto range=regionRange(obs,seed,region);
            ++testedRanges;
            int lo=*sums.begin(), hi=*sums.rbegin();
            require(range.minimum==cv::Vec3i::all(lo) && range.maximum==cv::Vec3i::all(hi));
            for (int value=lo; value<=hi; ++value) {
                require(sums.contains(value));
                cv::Vec3i target(value,hi+lo-value,lo);
                auto pic=realizeSum(obs,seed,region,target);
                auto total=cv::sum(pic(region));
                for (int c=0; c<3; ++c) require(total[c]==target[c]);
                require(!cv::norm(capture(pic,m),obs,cv::NORM_INF));
                ++testedSums;
            }
        }
    }
}

int main() {
    cv::setNumThreads(3);
    for (int length : {3,5,7,41}) exhaustive(length);
    {
        const Motion m{1,0,7,0.};
        const cv::Mat input(2,4,CV_8UC3,cv::Scalar::all(128));
        const Candidate seed{m,input};
        const cv::Rect part(1,0,1,2);
        auto unrestricted=regionRange(input,seed,part);
        require(unrestricted.minimum==cv::Vec3i::all(0));
        require(unrestricted.maximum==cv::Vec3i::all(510));
        auto local=regionRange(input,seed,part,Support::Local);
        require(local.minimum==cv::Vec3i::all(208));
        require(local.maximum==cv::Vec3i::all(304));
        for (int x=208; x<=304; ++x) {
            cv::Vec3i target(208,x,304);
            auto pic=realizeSum(input,seed,part,target,Support::Local);
            require(cv::norm(input,pic,cv::NORM_INF)<=24.);
        }
        invalid([&]{realizeSum(input,seed,part,{207,256,256},Support::Local);});
        invalid([&]{realizeSum(input,seed,part,{0,511,256});});
        invalid([&]{regionRange(input,seed,{4,0,1,1});});
        invalid([&]{regionRange(input,seed,{-1,0,1,1});});
        invalid([&]{regionRange(input,seed,{});});
        invalid([&]{regionRange(input,Candidate{m,cv::Mat::zeros(input.size(),input.type())},part);});
    }
    std::cout<<"Verified "<<testedRanges<<" regional extrema and "<<testedSums<<" intermediate triples.\n";
    cv::RNG rng(683);
    cv::Mat photo(512,512,CV_8UC3);
    rng.fill(photo,cv::RNG::UNIFORM,0,256);
    for (const auto m : {Motion{1,0,5}, {0,1,11}, {1,1,19}, {1,-1,31}}) {
        for (const cv::Size size : {cv::Size(1,1), {1,7}, {6,1}, {13,23}, {47,32}}) {
            cv::Mat x = photo(cv::Rect({},size)), guide;
            x.convertTo(guide,CV_32F);
            auto obs = capture(x,m);
            require(!cv::norm(project(obs,guide,m),x,cv::NORM_INF));
            cv::Rect block((size.width-1)/2,(size.height-1)/2,1,1);
            const Candidate seed{m,x};
            auto bounds=regionRange(obs,seed,block,Support::Local);
            auto witness=realizeSum(obs,seed,block,(bounds.minimum+bounds.maximum)/2,Support::Local);
            require(cv::norm(x,witness,cv::NORM_INF)<=24.);
            for (int i=0; i<x.rows; ++i) for (int j=0; j<x.cols; ++j) {
                if (std::max(std::abs(i-block.y),std::abs(j-block.x))>=12)
                    require(witness.at<cv::Vec3b>(i,j)==x.at<cv::Vec3b>(i,j));
            }
        }
        auto obs = capture(photo,m);
        auto regions=featureRegions(m);
        std::array<cv::Vec3i,3> targets;
        for (int i=0; i<3; ++i) {
            auto range=regionRange(obs,{m,photo},regions[i],Support::Local);
            targets[i]=i==0?range.minimum:i==1?range.maximum:(range.minimum+range.maximum)/2;
        }
        auto witness=featureWitness(obs,{m,photo},targets);
        require(!cv::norm(capture(witness,m),obs,cv::NORM_INF));
        for (int i=0; i<3; ++i) {
            const auto s=cv::sum(witness(regions[i]));
            for (int j=0; j<3; ++j) require(s[j]==targets[i][j]);
        }
        bool found = false;
        for (const auto& candidate : restore(obs)) {
            auto k = candidate.motion;
            require(!cv::norm(capture(candidate.image,k),obs,cv::NORM_INF));
            if (k.dx==m.dx && k.dy==m.dy && k.length==m.length) found=true;
        }
        require(found);
    }
    require(restore(cv::Mat::zeros(512,512,CV_8UC3)).empty());
    invalid([&]{ capture(photo,{1,1,4}); });
    invalid([&]{ capture(photo,{0,0,5}); });
    invalid([&]{ estimate(photo.row(0)); });
    invalid([&]{ project(photo,photo,{1,0,3}); });
    cv::Mat guide(512,512,CV_32FC3,cv::Scalar::all(std::numeric_limits<float>::quiet_NaN()));
    invalid([&]{ project(photo,guide,{1,0,3}); });
    std::cout << "Passed 324 feasibility comparisons, 20 boundary cases, 4 blind estimates and input checks\n";
}
