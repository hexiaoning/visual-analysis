#include "supported_crop.h"
#include <iostream>
#include <cassert>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char** argv) {
    using visual::screen::supportedCrop;
    const cv::Matx23d id(1,0,0,0,1,0);
    cv::Mat image(512,512,CV_8UC3,cv::Scalar(15,15,15));
    cv::rectangle(image, {200,45,100,10}, {255,255,255}, -1);
    const auto full = supportedCrop(image, id);
    assert(!cv::countNonZero(full.outside));
    assert(cv::norm(image, full.pixels, cv::NORM_INF) == 0.);
    const auto clipped = supportedCrop(image, {1,0,0,0,1,100});
    assert(cv::countNonZero(clipped.outside) == 512*100);
    assert(clipped.pixels.at<cv::Vec3b>(50,220)[0] < 45);
    assert(clipped.pixels.at<cv::Vec3b>(150,220)[0] == 255);
    for (const auto& pose : {cv::Matx23d::zeros(), cv::Matx23d(1,0,640,0,1,640)}) {
        try { supportedCrop(image, pose); return 2; }
        catch (const std::invalid_argument&) {}
    }
    if (argc == 1) return 0;
    std::string file;
    while (std::getline(std::cin, file)) {
        cv::Matx23d pose;
        for (double& v : pose.val) if (!(std::cin >> v)) return 3;
        std::cin.ignore(1000, '\n');
        auto src = cv::imread(file);
        auto crop = supportedCrop(src, pose);
        cv::Mat old;
        cv::warpAffine(src, old, pose, {512,512}, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        assert(cv::norm(old, crop.pixels, cv::NORM_INF, ~crop.outside) == 0.);
        std::cout << cv::countNonZero(crop.outside) << ' '
                  << cv::norm(old, crop.pixels, cv::NORM_INF) << std::endl;
        if (argc == 3) cv::imwrite(std::string(argv[2]) + ".png", crop.pixels);
    }
}
