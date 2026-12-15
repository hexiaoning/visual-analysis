#include "observed_detail.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <opencv2/core/ocl.hpp>
#include <opencv2/imgproc.hpp>

namespace visual::screen {
namespace {

constexpr int side = 512;
constexpr std::array<double, 6> scales{.6, 1.25, 2.15, 4.1, 8., 14.};
using Filters = std::array<cv::Mat, scales.size()>;

cv::Mat blur(const cv::Mat& src, double sigma) {
    cv::Mat dst;
    cv::GaussianBlur(src, dst, {}, sigma, sigma, cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED);
    return dst;
}

double deviation(const cv::Mat& x) {
    cv::Scalar mean, sigma;
    cv::meanStdDev(x, mean, sigma);
    return sigma[0];
}

// A Fourier spectrum wraps at the Nyquist boundary.
cv::Mat circularBlur(const cv::Mat& src, double sigma) {
    const int pad = static_cast<int>(3*sigma+1);
    cv::Mat padded;
    cv::copyMakeBorder(src, padded, pad, pad, pad, pad, cv::BORDER_WRAP | cv::BORDER_ISOLATED);
    return blur(padded, sigma)(cv::Rect(pad, pad, src.cols, src.rows));
}

cv::Mat suppressGrid(const cv::Mat& y) {
    cv::Mat high = y-blur(y, 3.);
    static const cv::Mat window = [] {
        cv::Mat w;
        cv::createHanningWindow(w, {side, side}, CV_32F);
        return cv::Mat(w.mul(w));
    }();
    cv::Mat spectrum, planes[2], amplitude;
    cv::dft(high.mul(window), spectrum, cv::DFT_COMPLEX_OUTPUT);
    cv::split(spectrum, planes);
    cv::magnitude(planes[0], planes[1], amplitude);
    cv::log(amplitude+1., amplitude);
    cv::Mat notch = (circularBlur(amplitude, 1.4)-circularBlur(amplitude, 10.)-.60)*.83;
    cv::max(notch, 0., notch);
    cv::min(notch, 1., notch);
    cv::dilate(notch, notch, cv::Mat::ones(5, 5, CV_8U));
    cv::Mat weights = circularBlur(notch, 1.).clone();
    for (int row = 0; row < side; ++row) {
        float* line = weights.ptr<float>(row);
        for (int col = 0; col < side; ++col) {
            const double radius = std::hypot(std::min(row, side-row), std::min(col, side-col))/side;
            line[col] = std::min(1.f, line[col]*1.18f)*static_cast<float>(std::clamp((radius-.060)/.054, 0., 1.));
        }
    }
    // Taper only the detection pass. Preserve conjugate symmetry during removal.
    cv::dft(high, spectrum, cv::DFT_COMPLEX_OUTPUT);
    for (int row = 0; row < side; ++row) {
        auto* line = spectrum.ptr<cv::Vec2f>(row);
        const float* a = weights.ptr<float>(row);
        const float* b = weights.ptr<float>((side-row)%side);
        for (int col = 0; col < side; ++col) {
            line[col] *= .5f*(a[col]+b[(side-col)%side]);
        }
    }
    cv::Mat grid;
    cv::idft(spectrum, grid, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
    return y-grid;
}

bool gpuScales(const cv::Mat& src, Filters& bank) {
    try {
        if (!cv::ocl::useOpenCL() || !(cv::ocl::Device::getDefault().type() & cv::ocl::Device::TYPE_GPU)) {
            return false;
        }
        static const cv::ocl::ProgramSource program("portrait", "observed_bank_v1", R"CLC(
            int mirror(int i) { return i<0 ? -i : (i>=512 ? 1022-i : i); }
            __kernel void filter_bank(__global const float* src, int pitch, __global const float* taps,
                                      __global float* dst, int stride, int vertical) {
                int x = get_global_id(0), y = get_global_id(1), k = get_global_id(2);
                int offset = 114*k;
                int r = (int)taps[offset];
                float accum = 0.f;
                for (int j=-r; j<=r; ++j) {
                    int i = vertical ? ((k*512+mirror(y+j))*pitch+x) : (y*pitch+mirror(x+j));
                    accum += src[i]*taps[offset+1+r+j];
                }
                dst[(k*512+y)*stride+x] = accum;
            }
        )CLC", "");
        cv::ocl::Kernel pass("filter_bank", program);
        if (pass.empty()) return false;
        cv::Mat table = cv::Mat::zeros(static_cast<int>(scales.size()), 114, CV_32F);
        for (int k = 0; k < table.rows; ++k) {
            const int size = cvRound(8.*scales[k]+1.) | 1;
            table.at<float>(k, 0) = static_cast<float>(size/2);
            cv::transpose(cv::getGaussianKernel(size, scales[k], CV_32F), table.row(k).colRange(1, size+1));
        }
        cv::UMat image, taps, tmp(side*table.rows, side, CV_32F), out(tmp.size(), CV_32F);
        table.copyTo(taps);
        src.copyTo(image);
        if (!taps.isContinuous()) return false;
        using Arg = cv::ocl::KernelArg;
        auto apply = [&](const cv::UMat& a, cv::UMat& b, int vertical) {
            std::size_t grid[]{side, side, scales.size()};
            pass.args(Arg::PtrReadOnly(a), static_cast<int>(a.step1()), Arg::PtrReadOnly(taps),
                      Arg::PtrWriteOnly(b), static_cast<int>(b.step1()), vertical);
            return pass.run(3, grid, nullptr, true);
        };
        if (!apply(image, tmp, 0) || !apply(tmp, out, 1)) return false;
        cv::Mat stack;
        out.copyTo(stack);
        if (!cv::checkRange(stack)) return false;
        for (int k = 0; k < table.rows; ++k) bank[k] = stack.rowRange(k*side, (k+1)*side);
        return true;
    } catch (const cv::Exception&) {
        return false;
    }
}

std::string_view route(const cv::Mat& gray) {
    const auto area = gray(cv::Rect(128, 155, 256, 256));
    const auto a = blur(area, .72), b = blur(area, 1.45), c = blur(area, 3.), d = blur(area, 6.);
    const double noise = deviation(area-a), middle = deviation(b-c);
    const double fineRatio = deviation(a-b)/std::max(middle, .01);
    const double coarseRatio = middle/std::max(deviation(c-d), .01);
    if ((fineRatio<.4 && coarseRatio<.54 && (cv::mean(area)[0]<96. || noise<.36)) ||
        (coarseRatio>.73 && fineRatio<1.05 && noise<4.)) return "focus";
    if (noise<2.06 && fineRatio>.48 && coarseRatio<.80) return "carrier";
    return "regular";
}

cv::Mat regular(const cv::Mat& y, const cv::Mat& clean, bool preferGpu, bool& usedGpu) {
    Filters bank;
    usedGpu = preferGpu && gpuScales(clean, bank);
    if (!usedGpu) {
        for (std::size_t k = 0; k < scales.size(); ++k) bank[k] = blur(clean, scales[k]);
    }
    const auto& [a,b,c,d,e,f] = bank;
    const cv::Mat noise = clean-blur(clean,.65), structural = b-d;
    cv::Mat support = blur(structural.mul(structural),4.);
    cv::Mat trust = support/(support+4.*blur(noise.mul(noise),4.)+1.4);
    cv::Mat dx,dy;
    cv::Sobel(b, dx, -1, 1, 0, 3, .125, 0., cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED);
    cv::Sobel(b, dy, -1, 0, 1, 3, .125, 0., cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED);
    cv::Mat xx = blur(dx.mul(dx),3.), xy = blur(dx.mul(dy),3.), yy = blur(dy.mul(dy),3.);
    cv::Mat magnitude;
    cv::magnitude(xx-yy, 2.*xy, magnitude);
    const cv::Mat coherence = magnitude/(xx+yy+.5);
    const cv::Mat weight = trust.mul(.35+.65*coherence);
    const cv::Rect face(126,166,260,240);
    const double grain = deviation(cv::Mat(y-blur(y,.65))(face));
    const double light = cv::mean(y(face))[0];
    const double ratio = deviation(c(face)-d(face))/std::max(.1,deviation(d(face)-e(face)));
    const double noisy = std::clamp((grain-1.55)/1.25,0.,1.);
    const double sharp = std::clamp((ratio-.48)*6.,0.,1.);
    const double diffuse = (1.-noisy)*std::clamp((light-134.)/33.,0.,1.);
    const double local = (.34+.28*sharp)*(1.-.75*diffuse);
    cv::Mat guide = b+(.34*noisy*sharp+local-.65)*(b-c)+weight.mul(a-b)*(.26+noisy*.55);
    guide = guide*(1.-diffuse)+diffuse*blur(clean,1.65+3.20*diffuse);
    cv::Mat boost = (.40-.26*noisy)*(.6+.55*sharp)*(d-f)+.21*(c-e);
    for (int i=0; i<side; ++i) {
        auto* row = guide.ptr<float>(i);
        const auto* delta = boost.ptr<float>(i);
        for (int j=0; j<side; ++j) row[j] += 47.f*std::tanh(delta[j]/47.f);
    }
    return guide;
}
}

ObservedDetail observedDetail(const cv::Mat& input, bool preferGpu) {
    if (input.type()!=CV_8UC3 || input.size()!=cv::Size(side,side)) {
        throw std::invalid_argument("Expected one aligned 512 by 512 BGR8 photograph");
    }
    cv::Mat signal, y, gray, result;
    input.convertTo(signal, CV_32F);
    cv::cvtColor(signal, y, cv::COLOR_BGR2GRAY);
    cv::cvtColor(y, gray, cv::COLOR_GRAY2BGR);
    const cv::Mat chroma = blur(signal-gray,1.8);
    ObservedDetail output;
    output.route = route(y);
    if (output.route=="regular") {
        result = regular(y, suppressGrid(y), preferGpu, output.usedOpenCl);
    } else {
        cv::Mat boost;
        if (output.route=="focus") {
            result = blur(y,1.22);
            boost = 1.55*(result-blur(y,3.8))+.40*(blur(y,2.)-blur(y,9.));
        } else {
            const auto clean = suppressGrid(y);
            result = blur(clean,3.55);
            boost = .82*(result-blur(clean,9.))+.51*(blur(clean,4.1)-blur(clean,14.));
        }
        for (int i=0; i<side; ++i) {
            auto* row = result.ptr<float>(i);
            const auto* delta = boost.ptr<float>(i);
            for (int j=0; j<side; ++j) row[j] += 44.f*std::tanh(delta[j]/44.f);
        }
    }
    cv::cvtColor(result, gray, cv::COLOR_GRAY2BGR);
    cv::Mat(chroma+gray).convertTo(output.image,CV_8U);
    return output;
}

}  // namespace visual::screen