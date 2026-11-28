#include "source_evidence.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace portrait_selection {
namespace {

constexpr int side = 192;
using Four = std::array<float, 4>;
using FourMats = std::array<cv::Mat, 4>;
using Bands = std::array<cv::Mat, 3>;
using Regional = std::array<Four, 3>;
using Row = std::array<double, source_evidence_dimensions>;
using Board = std::array<Row, 4>;

struct Face {
    cv::Mat grey;
    Bands signature;
    Regional strength;
    cv::Mat low;
};

struct Spatial {
    FourMats eyes;
    std::array<FourMats,2> folds;
};

cv::Mat luminance(const cv::Mat& portrait) {
    if (portrait.size() != cv::Size(512, 512) || portrait.type() != CV_8UC3)
        throw std::invalid_argument("Expected an aligned 512x512 BGR portrait");
    cv::Mat reduced, pixels;
    cv::resize(portrait, reduced, {side, side}, 0, 0, cv::INTER_AREA);
    reduced.convertTo(pixels, CV_32FC3, 1. / 255.);
    cv::Mat light(side, side, CV_32F);
    for (int y = 0; y < side; ++y) {
        const auto* row = pixels.ptr<cv::Vec3f>(y);
        auto* result = light.ptr<float>(y);
        for (int x = 0; x < side; ++x)
            result[x] = .2126f * row[x][2] + .7152f * row[x][1] + .0722f * row[x][0];
    }
    return light;
}

Spatial spatial() {
    const std::array<std::array<float,4>,4> regions{{
        {.352f,.477f,.085f,.091f},{.641f,.477f,.085f,.091f},
        {.50f,.577f,.083f,.103f},{.50f,.704f,.114f,.096f}
    }};
    Spatial result;
    for (std::size_t k=0; k<regions.size(); ++k) {
        const auto [u,v,w,h]=regions[k];
        cv::Mat filter(side,side,CV_32F);
        for (int y=0; y<side; ++y)
            for (int x=0; x<side; ++x) {
                const float px=(x+.5f)/side, py=(y+.5f)/side;
                const float scope=std::clamp((1.f-std::hypot((px-.5f)/.4f,(py-.575f)/.39f))*2.7f,0.f,1.f);
                const float rad=std::pow((px-u)/w,2.f)+std::pow((py-v)/h,2.f);
                filter.at<float>(y,x)=std::exp(-.5f*rad)*scope*scope;
            }
        filter/=cv::sum(filter)[0];
        result.eyes[k]=filter;
        for (int f=0; f<2; ++f) {
            cv::Mat split=cv::Mat::zeros(side,side,CV_32F);
            for (int y=0; y<side; ++y)
                for (int x=0; x<side; ++x)
                    if ((y/7+x/8)%2==f) split.at<float>(y,x)=filter.at<float>(y,x);
            result.folds[f][k]=std::move(split);
        }
    }
    return result;
}

cv::Mat blur(const cv::Mat& image, double sigma) {
    cv::Mat result;
    cv::GaussianBlur(image, result, {}, sigma, 0., cv::BORDER_REFLECT_101);
    return result;
}

Bands waves(const cv::Mat& image) {
    constexpr std::array<double,4> scales{.61,1.36,2.84,5.};
    cv::Mat last=blur(image,scales[0]);
    Bands pieces;
    for (std::size_t i=0;i<pieces.size();++i) {
        cv::Mat softened=blur(image,scales[i+1]);
        pieces[i]=last-softened;
        last=std::move(softened);
    }
    return pieces;
}

Four weighted(const cv::Mat& moments,const FourMats& masks) {
    Four values{};
    for (std::size_t i=0;i<masks.size();++i)
        values[i]=static_cast<float>(moments.dot(masks[i]));
    return values;
}

Regional product(const Bands& a,const Bands& b,const FourMats& windows) {
    Regional answer{};
    for (std::size_t i=0;i<answer.size();++i)
        answer[i]=weighted(a[i].mul(b[i]),windows);
    return answer;
}

Face describe(const cv::Mat& g,const FourMats& masks) {
    auto decomposition=waves(g);
    Regional energy=product(decomposition,decomposition,masks);
    for (auto& band:energy)
        for (auto& value:band) value=std::sqrt(value+2.e-6f);
    return {g,std::move(decomposition),energy,blur(g,2.7)};
}

Regional direction_match(const Face& x,const Face& y,const FourMats& masks) {
    auto result=product(x.signature,y.signature,masks);
    for (std::size_t i=0;i<result.size();++i)
        for (std::size_t k=0;k<result[i].size();++k)
            result[i][k]=std::clamp(result[i][k]/(x.strength[i][k]*y.strength[i][k]),-1.f,1.f);
    return result;
}

struct CameraChoice {
    Bands start;
    Regional gain;
    std::size_t scale;
};

std::array<std::array<float,8>,4> folded(const Face& source,const FourMats& proposals,
                                        const Spatial& windows) {
    FourMats exposure;
    cv::Mat mean=cv::Mat::zeros(side,side,CV_32F);
    for (std::size_t p=0;p<proposals.size();++p) {
        cv::pow(proposals[p],2.2,exposure[p]);
        mean+=exposure[p];
    }
    mean*=.25f;
    cv::Mat nominal;
    cv::pow(mean,1./2.2,nominal);
    constexpr std::array<double,4> strengths{.36,.93,1.55,2.35};
    std::array<Bands,4> models;
    for (std::size_t i=0;i<models.size();++i) models[i]=waves(blur(nominal,strengths[i]));
    std::array<CameraChoice,2> selected;
    for (std::size_t fold=0;fold<selected.size();++fold) {
        const auto& mask=windows.folds[fold];
        const auto truth=product(source.signature,source.signature,mask);
        double best=std::numeric_limits<double>::infinity();
        for (std::size_t i=0;i<models.size();++i) {
            const auto square=product(models[i],models[i],mask);
            const auto cross=product(models[i],source.signature,mask);
            Regional gain{};
            double error=0.;
            for (int band=1;band<3;++band)
                for (int part=0;part<4;++part) {
                    const float x=std::clamp(cross[band][part]/(square[band][part]+1.e-6f),.68f,1.46f);
                    gain[band][part]=x;
                    error+=(square[band][part]*x*x-2.f*cross[band][part]*x+truth[band][part])/
                        (truth[band][part]+2.e-6f);
                }
            if (error<best) {
                best=error;
                selected[fold]={models[i],gain,i};
            }
        }
    }
    std::array<std::array<float,8>,4> result{};
    for (std::size_t i=0;i<exposure.size();++i) {
        cv::Mat adjusted=.84f*mean+.16f*exposure[i], transformed;
        cv::pow(adjusted,1./2.2,transformed);
        Four average{};
        Four minimum{};
        minimum.fill(std::numeric_limits<float>::infinity());
        for (std::size_t fold=0;fold<selected.size();++fold) {
            const auto& mask=windows.folds[1-fold];
            const auto& choice=selected[fold];
            const auto prediction=waves(blur(transformed,strengths[choice.scale]));
            const auto start=product(choice.start,choice.start,mask);
            const auto alter=product(prediction,prediction,mask);
            const auto old=product(choice.start,source.signature,mask);
            const auto fresh=product(prediction,source.signature,mask);
            const auto amplitude=product(source.signature,source.signature,mask);
            for (int band=1;band<3;++band)
                for (int j=0;j<4;++j) {
                    const float c=choice.gain[band][j];
                    const float value=((start[band][j]-alter[band][j])*c*c-2.f*(old[band][j]-fresh[band][j])*c)/
                        (amplitude[band][j]+2.e-6f);
                    average[j]+=.25f*value;
                    minimum[j]=std::min(minimum[j],value);
                }
        }
        std::copy(average.begin(),average.end(),result[i].begin());
        std::copy(minimum.begin(),minimum.end(),result[i].begin()+4);
    }
    return result;
}

Board measures(const cv::Mat& raw,const FourMats& picks,const FourMats& prior,const Spatial& windows) {
    auto source=describe(raw,windows.eyes);
    const auto camera=folded(source,picks,windows);
    Board answer{};
    for (std::size_t i=0;i<picks.size();++i) {
        auto current=describe(picks[i],windows.eyes), anchor=describe(prior[i],windows.eyes);
        auto append=[it=answer[i].begin()](const auto& values) mutable {
            it=std::copy(values.begin(),values.end(),it);
        };
        for (const auto& match:direction_match(current,source,windows.eyes)) append(match);
        for (const auto& match:direction_match(current,anchor,windows.eyes)) append(match);
        for (const auto* target:{&source,&anchor}) {
            for (std::size_t order=0;order<current.strength.size();++order) {
                Four deltas{};
                for (std::size_t j=0;j<deltas.size();++j)
                    deltas[j]=std::log(current.strength[order][j]/target->strength[order][j]);
                append(deltas);
            }
        }
        append(weighted(cv::abs(current.low-source.low),windows.eyes));
        append(weighted(cv::abs(current.low-anchor.low),windows.eyes));
        cv::Mat disallowed=(current.grey<.018f)|(current.grey>.982f);
        cv::Mat indicator;
        disallowed.convertTo(indicator,CV_32F,1./255.);
        append(weighted(indicator,windows.eyes));
        auto amp=[](const Face& p) {
            return std::max(1.e-4f,.25f*(p.strength[0][0]+p.strength[0][1]+p.strength[0][2]+p.strength[0][3]));
        };
        cv::Mat overlap=current.signature[0].mul(source.signature[0]);
        overlap/=amp(current)*amp(source);
        append(weighted(overlap,windows.eyes));
        append(camera[i]);
    }
    return answer;
}

std::array<double,4> score(const Board& table,const SourceEvidenceModel& model) {
    std::array<double,4> result{};
    for (std::size_t f=0;f<source_evidence_dimensions;++f) {
        const double avg=.25*(table[0][f]+table[1][f]+table[2][f]+table[3][f]);
        for (std::size_t k=0;k<table.size();++k)
            result[k]+=std::clamp((table[k][f]-avg)/model.scale[f],-4.,4.)*model.coefficients[f];
    }
    return result;
}

}

std::array<double, 4> rank_source_evidence(const cv::Mat& source, const FourMats& proposals,
    const FourMats& prior, const SourceEvidenceModel& model) {
    if (!std::all_of(model.scale.begin(), model.scale.end(),
                     [](double value) { return std::isfinite(value) && value > 0.; }) ||
        !std::all_of(model.coefficients.begin(), model.coefficients.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Source ranking needs finite weights and positive finite scales");

    FourMats reduced, previous;
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        reduced[i] = luminance(proposals[i]);
        previous[i] = luminance(prior[i]);
    }
    static const auto windows = spatial();
    const auto values = score(measures(luminance(source), reduced, previous, windows), model);
    if (!std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Source ranking scores must be finite");
    return values;
}

}
