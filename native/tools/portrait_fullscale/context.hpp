// Experimental GFPGAN 1.4 split. No reference face is available at inference.
#pragma once
#include <openvino/op/parameter.hpp>
#include <cmath>

namespace context_probe {
inline float mask(int x, int y, int side, bool upper) {
    const float dx=((x+.5f)*512/side-256)/(upper ? 119.f : 81.f);
    const float dy=((y+.5f)*512/side-(upper ? 234 : 372))/(upper ? 43.f : 39.f);
    return std::exp(-.5f*(dx*dx*dx*dx+dy*dy*dy*dy));
}

// Reduce neutral glare only when a dark face crop has a dominant channel.
inline cv::Mat chromatic(const cv::Mat& raw, const cv::Mat& fallback) {
    const cv::Rect face(125,190,260,200);
    cv::Mat src;
    raw.convertTo(src,CV_32F);
    cv::GaussianBlur(src,src,{},2.);
    std::vector<cv::Mat> planes;
    cv::split(src,planes);
    auto quantile=[&](const cv::Mat& p,int percent) {
        auto roi=p(face).clone();
        auto data=roi.ptr<float>();
        auto position=data+roi.total()*percent/100;
        std::nth_element(data,position,data+roi.total());
        return *position;
    };
    std::array<float,3> levels{};
    for (int j=0;j<3;++j) levels[j]=quantile(planes[j],50);
    int channel=int(std::max_element(levels.begin(),levels.end())-levels.begin());
    std::sort(levels.begin(),levels.end());
    if (levels[1]>75 || levels[2]<1.45f*(levels[1]+4)) return fallback;
    cv::Mat mono=planes[channel]-.4f*(planes[(channel+1)%3]+planes[(channel+2)%3]);
    cv::max(mono,0.,mono);
    cv::pow(mono/std::max(32.f,quantile(mono,95)),.72,mono);
    cv::GaussianBlur(mono,mono,{},3.4);
    mono*=222.f;
    cv::min(mono,255.,mono);
    cv::pow(mono/255.,.65,mono);
    cv::Mat luminance, result;
    cv::cvtColor(src,luminance,cv::COLOR_BGR2GRAY);
    for (auto& p : planes) p=.75f*255*mono+.25f*p+.35f*(p-luminance);
    cv::merge(planes,result);
    result.convertTo(result,CV_8U);
    return result;
}

class Decoder {
    ov::InferRequest encoder, decoder;
    using Features=std::vector<ov::Tensor>;

    Features encode(const cv::Mat& input, size_t count) {
        auto blob=cv::dnn::blobFromImage(input,1./127.5,{},cv::Scalar::all(127.5),true);
        auto in=encoder.get_input_tensor();
        if (in.get_element_type()!=ov::element::f32 || in.get_shape()!=ov::Shape{1,3,512,512})
            throw std::runtime_error("Unexpected GFPGAN input");
        std::copy_n(blob.ptr<float>(),blob.total(),in.data<float>());
        encoder.infer();
        Features result;
        for (size_t i=0;i<count;++i) {
            auto tensor=encoder.get_output_tensor(i);
            result.emplace_back(tensor.get_element_type(),tensor.get_shape());
            tensor.copy_to(result.back());
        }
        return result;
    }

public:
    Decoder(ov::Core& core, const std::shared_ptr<ov::Model>& model) {
        std::vector<std::string> names{"/network/Reshape_1_output_0"};
        for (int i=0;i<7;++i) for (auto kind : {"scale","shift"}) {
            auto prefix=std::string("condition_")+kind+"."+std::to_string(i);
            names.push_back("/network/"+prefix+"/"+prefix+".2/Conv_output_0");
        }
        ov::OutputVector ports;
        ov::ParameterVector params;
        for (auto& name : names) {
            for (auto& node : model->get_ordered_ops()) for (auto port : node->outputs())
                if (port.get_names().count(name)) ports.push_back(port);
            if (ports.size()!=params.size()+1) throw std::runtime_error("Missing modulation tensor "+name);
            const auto& port=ports.back();
            size_t k=params.empty()?0:(params.size()-1)/2;
            size_t side=size_t(8)<<k;
            ov::Shape expected=params.empty()?ov::Shape{1,16,512}:ov::Shape{1,std::min<size_t>(256,16384/side),side,side};
            if (port.get_shape()!=expected || port.get_element_type()!=ov::element::f32)
                throw std::runtime_error("Unexpected modulation layout");
            params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32,expected));
        }
        for (size_t j=0;j<ports.size();++j) ports[j].replace(params[j]->output(0));
        auto enc=std::make_shared<ov::Model>(ports,model->get_parameters());
        auto dec=std::make_shared<ov::Model>(model->get_results(),params);
        auto compile=[&](auto graph) {
            return core.compile_model(graph,"CPU",ov::hint::inference_precision(ov::element::f32),
                                      ov::inference_num_threads(3)).create_infer_request();
        };
        encoder=compile(enc);
        decoder=compile(dec);
    }

    template<class Save>
    void run(const cv::Mat& image, Save save) {
        if (image.size()!=cv::Size(512,512) || image.type()!=CV_8UC3)
            throw std::invalid_argument("Expected aligned BGR image");
        cv::Mat src, coarse;
        image.convertTo(src,CV_32F);
        cv::GaussianBlur(src,coarse,{},28.8);
        auto masked=[&](bool upper) {
            cv::Mat out(image.size(),image.type());
            for (int y=0;y<512;++y) for (int x=0;x<512;++x) {
                auto a=src.at<cv::Vec3f>(y,x);
                out.at<cv::Vec3b>(y,x)=a+(coarse.at<cv::Vec3f>(y,x)-a)*mask(x,y,512,upper);
            }
            return encode(out,11);
        };
        auto a=encode(image,15), b=masked(true), c=masked(false);
        const float weights[][2]={{0,0},{-.75f,.85f},{.85f,-.75f},{.85f,.85f},{-.75f,-.75f}};
        int index=0;
        for (auto& w : weights) {
            for (size_t j=0;j<a.size();++j) {
                auto dest=decoder.get_input_tensor(j);
                a[j].copy_to(dest);
                if (j<3 || j>=11 || index==0) continue;
                int s=int(dest.get_shape()[2]);
                auto result=dest.data<float>(), eyes=b[j].data<float>(), lips=c[j].data<float>();
                const auto count=dest.get_size();
                for (int y=0;y<s;++y) for (int x=0;x<s;++x) {
                    float u=w[0]*mask(x,y,s,true), v=w[1]*mask(x,y,s,false);
                    for (size_t k=y*s+x;k<count;k+=s*s) {
                        float t=result[k];
                        result[k]=t+u*(t-eyes[k])+v*(t-lips[k]);
                    }
                }
            }
            decoder.infer();
            auto out=decoder.get_output_tensor();
            if (out.get_shape()!=ov::Shape{1,3,512,512} || out.get_element_type()!=ov::element::f32)
                throw std::runtime_error("Invalid decoder layout");
            cv::Mat pic(512,512,CV_8UC3);
            for (int i=0;i<512*512;++i) for (int j=0;j<3;++j) {
                float t=out.data<float>()[(2-j)*512*512+i];
                if (!std::isfinite(t)) throw std::runtime_error("Invalid pixel");
                pic.data[i*3+j]=cv::saturate_cast<uchar>((t+1.f)*127.5f);
            }
            save(index++,pic);
        }
    }
};
} // namespace context_probe