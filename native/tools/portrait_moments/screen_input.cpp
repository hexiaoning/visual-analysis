#include "sharp_views.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>

namespace portrait_moments {
using namespace cv;
namespace {
constexpr int side = 128, step = 64;
Mat smooth(const Mat &x, double s) {
    Mat y;
    GaussianBlur(x, y, {}, s);
    return y;
}
Mat periodic(const Mat &x, int margin) {
    Mat out;
    copyMakeBorder(x, out, margin, margin, margin, margin, BORDER_WRAP | BORDER_ISOLATED);
    return out;
}

Mat gridMask(const Mat &signal, const Mat &window) {
    std::array<Mat, 49> contrasts;
    int index = 0;
    // Estimate spectral peaks only in the interior tiles. Reflected boundary
    // pixels are used for reconstructing the border, not for detecting peaks.
    for (int y = step; y < 512; y += step)
        for (int x = step; x < 512; x += step) {
            Mat spec, mag, background;
            dft(signal(Rect(x, y, side, side)).mul(window), spec, DFT_COMPLEX_OUTPUT);
            Mat fields[2];
            split(spec, fields);
            magnitude(fields[0], fields[1], mag);
            cv::log(mag + 1., mag);
            medianBlur(periodic(mag, 2), background, 5);
            contrasts[index++] = mag - background(Rect(2, 2, side, side));
        }
    Mat peaks(side, side, CV_32F), ramp(side, side, CV_32F);
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j) {
            double radius = std::hypot(std::min(i, side - i), std::min(j, side - j)) / side;
            std::array<float, 49> values;
            for (size_t k = 0; k < values.size(); ++k)
                values[k] = contrasts[k].at<float>(i, j);
            std::nth_element(values.begin(), values.begin() + 24, values.end());
            peaks.at<float>(i, j) = radius > .085 ? std::clamp((values[24] - .57f) / .94f, 0.f, 1.f) : 0.f;
            ramp.at<float>(i, j) = float(std::clamp((radius - .075) / .05, 0., 1.));
        }
    Mat grown;
    dilate(periodic(peaks, 2), grown, Mat());
    Mat mask = smooth(periodic(grown(Rect(2, 2, side, side)), 5), .82);
    Mat combined = cv::max(peaks, mask(Rect(5, 5, side, side)));
    return combined.mul(ramp);
}
}

Mat screenInput(const Mat &image) {
    if (image.type() != CV_8UC3 || image.size() != Size(512, 512))
        throw std::invalid_argument("Expected an aligned BGR8 crop.");
    Mat pad, gray;
    copyMakeBorder(image, pad, step, step, step, step, BORDER_REFLECT_101 | BORDER_ISOLATED);
    pad.convertTo(pad, CV_32F);
    cvtColor(pad, gray, COLOR_BGR2GRAY);
    Mat sine(side, 1, CV_32F);
    for (int i = 0; i < side; ++i)
        sine.at<float>(i) = std::sin(std::numbers::pi_v<float> * (i + .5f) / side);
    Mat window = sine * sine.t();
    Mat mask = gridMask(gray - smooth(gray, 1.6), window);
    Mat components[]{mask, Mat::zeros(mask.size(), CV_32F)}, transfer;
    merge(components, 2, transfer);
    Mat residual = pad - smooth(pad, 2.);
    std::vector<Mat> planes;
    split(residual, planes);
    for (auto &plane : planes) {
        Mat removed = Mat::zeros(plane.size(), CV_32F);
        for (int i = 0; i <= 512; i += step)
            for (int j = 0; j <= 512; j += step) {
                Rect roi(j, i, side, side);
                Mat coeff, back;
                dft(plane(roi).mul(window), coeff, DFT_COMPLEX_OUTPUT);
                mulSpectrums(coeff, transfer, coeff, 0);
                idft(coeff, back, DFT_SCALE | DFT_REAL_OUTPUT);
                removed(roi) += back.mul(window);
            }
        plane = removed;
    }
    Mat artifact, clean, reduced;
    merge(planes, artifact);
    Mat x = pad - artifact;
    x(Rect(step, step, 512, 512)).convertTo(clean, CV_8U);
    resize(clean, reduced, {96, 96}, 0, 0, INTER_AREA);
    resize(reduced, clean, image.size(), 0, 0, INTER_CUBIC);
    return clean;
}
}
