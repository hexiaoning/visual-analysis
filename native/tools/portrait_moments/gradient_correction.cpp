#include "gradient_correction.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace portrait_moments {
namespace {
using namespace cv;

Mat boxAverage(const Mat& x, int width) {
    Mat mean;
    blur(x, mean, {width, width});
    return mean;
}

Mat smooth(const Mat& x, double sigma) {
    Mat filtered;
    GaussianBlur(x, filtered, {}, sigma);
    return filtered;
}

// Recover a scalar image from two forward differences. A positive screen
// removes the constant mode and limits drift at low spatial frequencies.
Mat gradientResidual(const Mat& x, const Mat& y, double screen) {
    Mat rhs(x.size(), CV_32F);
    for (int i = 0; i < x.rows; ++i) {
        const float* dx = x.ptr<float>(i);
        const float* dy = y.ptr<float>(i);
        const float* up = y.ptr<float>(i ? i-1 : y.rows-1);
        float* out = rhs.ptr<float>(i);
        for (int j = 0; j < x.cols; ++j)
            out[j]=dx[j ? j-1 : x.cols-1]-dx[j]+up[j]-dy[j];
    }
    Mat spectrum, result;
    dft(rhs, spectrum, DFT_COMPLEX_OUTPUT);
    std::vector<float> lambda(x.cols);
    for (int j = 0; j < x.cols; ++j)
        lambda[j]=static_cast<float>(2.-2.*std::cos(2.*CV_PI*j/x.cols));
    for (int i = 0; i < x.rows; ++i) {
        auto* row = spectrum.ptr<Vec2f>(i);
        for (int j = 0; j < x.cols; ++j)
            row[j]*=1.f/(lambda[i]+lambda[j]+static_cast<float>(screen*screen));
    }
    idft(spectrum, result, DFT_REAL_OUTPUT|DFT_SCALE);
    return result;
}

std::array<Mat, 2> differences(const Mat& y) {
    Mat dx(y.size(), CV_32F), dy(y.size(), CV_32F);
    for (int i = 0; i < y.rows; ++i) {
        const float* l = y.ptr<float>(i);
        const float* below = y.ptr<float>((i+1)%y.rows);
        auto* a = dx.ptr<float>(i);
        auto* b = dy.ptr<float>(i);
        for (int j = 0; j < y.cols; ++j) {
            a[j]=l[(j+1)%y.cols]-l[j];
            b[j]=below[j]-l[j];
        }
    }
    return {dx, dy};
}

Mat gradientEnergy(const Mat& a, const Mat& b) {
    Mat out;
    cv::sqrt(boxAverage(a.mul(a)+b.mul(b),33)+.04, out);
    return out;
}

}

std::array<cv::Mat, 2> gradientCorrections(const Mat& y, const Mat& aligned) {
    if (y.size() != Size(512, 512) || aligned.size() != y.size() ||
        y.type() != CV_32FC1 || aligned.type() != CV_32FC1 ||
        !checkRange(y) || !checkRange(aligned))
        throw std::invalid_argument("Expected two finite 512x512 luminance planes.");

    // Retain each exposure's orientation where registration is weak.
    // Normalizing both gradient fields in the same neighbourhood limits
    // amplification of arbitrary contrast in the generated draft.
    Mat low = y, ref = aligned;
    const double levels[]{1.65,4.6,11.};
    const double slopes[2][3]{{.55, .29, .12},{.80, .62, .38}};
    std::array<Mat, 2> delta{Mat::zeros(y.size(), CV_32F), Mat::zeros(y.size(), CV_32F)};
    for (int bandIndex = 0; bandIndex < 3; ++bandIndex) {
        const double sigma = levels[bandIndex];
        Mat u = smooth(y, sigma), v = smooth(aligned, sigma);
        auto l = differences(low-u);
        auto r = differences(ref-v);
        Mat lm = gradientEnergy(l[0], l[1]), rm = gradientEnergy(r[0], r[1]);
        Mat cosine = boxAverage(l[0].mul(r[0])+l[1].mul(r[1]),33)/lm.mul(rm);
        Mat strength = .34+.66*cv::min(1., cv::max(.08, cosine+.37));
        Mat gain = 1.24*cv::min(1.48, cv::max(.11, lm/rm));
        for (int j = 0; j < 2; ++j) {
            Mat f = strength*slopes[j][bandIndex], transfer = f.mul(gain);
            Mat dx = (1.-f).mul(l[0])+transfer.mul(r[0]);
            Mat dy = (1.-f).mul(l[1])+transfer.mul(r[1]);
            Mat amp = cv::min(1.7, cv::max(.85, lm/gradientEnergy(dx, dy)));
            delta[j]+=gradientResidual(amp.mul(dx)-l[0], amp.mul(dy)-l[1], .52/sigma);
        }
        low = u;
        ref = v;
    }
    return delta;
}
}
