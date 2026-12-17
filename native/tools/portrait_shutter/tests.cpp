#include "line_inverse.h"
#include <iostream>
#include <limits>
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
static void exhaustive(int length) {
    std::set<int> feasible;
    for (int j = 0; j < 10000; ++j) {
        int code = 0;
        for (int i = 0; i < 4; ++i) {
            int p = j, n = 0, sum = 0;
            for (int t = 0; t < 4; ++t, p /= 10) {
                if (std::abs(t-i) <= length/2) { sum += p%10; ++n; }
            }
            code = code*10+(sum+n/2)/n;
        }
        feasible.insert(code);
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
        if (!restored.empty()) require(!cv::norm(capture(restored,m),obs,cv::NORM_INF));
    }
}

int main() {
    cv::setNumThreads(3);
    for (int length : {3,5,7,41}) exhaustive(length);
    cv::RNG rng(683);
    cv::Mat photo(512,512,CV_8UC3);
    rng.fill(photo,cv::RNG::UNIFORM,0,256);
    for (const auto m : {Motion{1,0,5}, {0,1,11}, {1,1,19}, {1,-1,31}}) {
        for (const cv::Size size : {cv::Size(1,1), {1,7}, {6,1}, {13,23}, {47,32}}) {
            cv::Mat x = photo(cv::Rect({},size)), guide;
            x.convertTo(guide,CV_32F);
            auto obs = capture(x,m);
            require(!cv::norm(project(obs,guide,m),x,cv::NORM_INF));
        }
        auto obs = capture(photo,m);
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
