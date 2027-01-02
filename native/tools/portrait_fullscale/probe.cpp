// Independent full-resolution portrait experiment. No reference images at inference.
#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <numeric>
#include "context.hpp"

namespace fs = std::filesystem;
using cv::Mat;
namespace {
Mat smooth(const Mat& a, double sigma) {
    if (!sigma) return a;
    Mat b;
    cv::GaussianBlur(a, b, {}, sigma);
    return b;
}

void infer(ov::InferRequest& req, Mat image, double scale, double mean) {
    auto blob = cv::dnn::blobFromImage(image, scale, {}, cv::Scalar::all(mean), true);
    auto tensor = req.get_input_tensor();
    if (tensor.get_element_type() != ov::element::f32 ||
        tensor.get_shape() != ov::Shape{1,3,size_t(image.rows),size_t(image.cols)})
        throw std::runtime_error("Unexpected input layout");
    std::copy_n(blob.ptr<float>(), blob.total(), tensor.data<float>());
    req.infer();
}

Mat alignFace(ov::InferRequest& req, const Mat& source) {
    const std::vector<cv::Point2f> target{{192.98f,239.95f},{318.9f,240.19f},{256.63f,314.02f},
                                        {201.26f,371.41f},{313.09f,371.15f}};
    double best = .45;
    Mat affine;
    for (auto [sigma,width] : std::array<std::pair<double,int>,4>{{{0,640},{2,480},{2.5,320},{3,640}}}) {
        const double scale = double(width)/std::max(source.rows, source.cols);
        Mat image, canvas = Mat::zeros(640,640,CV_8UC3);
        cv::resize(smooth(source,sigma),image,{},scale,scale,cv::INTER_AREA);
        image.copyTo(canvas(cv::Rect({},image.size())));
        infer(req,canvas,1./128,127.5);
        for (int level=0;level<3;++level) {
            const int stride = 8 << level, side = 640/stride;
            auto scores = req.get_output_tensor(level), landmarks = req.get_output_tensor(level+6);
            if (scores.get_size()!=size_t(2*side*side) || landmarks.get_size()!=10*scores.get_size())
                throw std::runtime_error("Unexpected SCRFD output");
            auto start = scores.data<float>();
            auto it = std::max_element(start,start+scores.get_size());
            if (!std::isfinite(*it) || *it <= best) continue;
            const int idx = int(it-start);
            auto points = landmarks.data<float>() + idx*10;
            std::vector<cv::Point2f> xy;
            for (int j=0;j<5;++j)
                xy.emplace_back(float((double(idx/2%side)+points[2*j])*stride/scale),
                                float((double(idx/2/side)+points[2*j+1])*stride/scale));
            auto m = cv::estimateAffinePartial2D(xy,target,cv::noArray(),cv::LMEDS);
            if (m.empty() || !cv::checkRange(m)) continue;
            best = *it;
            affine = m;
        }
    }
    if (affine.empty()) throw std::runtime_error("No confident face");
    Mat aligned;
    cv::warpAffine(source,aligned,affine,{512,512},cv::INTER_CUBIC,cv::BORDER_REFLECT_101);
    return aligned;
}

Mat restore(ov::InferRequest& req, const Mat& input) {
    infer(req,input,1./127.5,127.5);
    auto out = req.get_output_tensor(0);
    if (out.get_shape()!=ov::Shape{1,3,512,512} || out.get_element_type()!=ov::element::f32)
        throw std::runtime_error("Unexpected GFPGAN output");
    auto ptr = out.data<float>();
    Mat result(512,512,CV_8UC3);
    for (int i=0;i<512*512;++i) for (int j=0;j<3;++j) {
        double v=ptr[(2-j)*512*512+i];
        if (!std::isfinite(v)) throw std::runtime_error("Invalid GFPGAN pixel");
        result.data[3*i+j]=cv::saturate_cast<uchar>((v+1.)*127.5);
    }
    return result;
}

// Shift the generator's sampling grid, then undo the shift before scoring.
Mat offsetImage(const Mat& image, cv::Point delta) {
    Mat result;
    cv::warpAffine(image,result,cv::Matx23d(1,0,delta.x,0,1,delta.y),
                   image.size(),cv::INTER_NEAREST,cv::BORDER_REFLECT_101);
    return result;
}

// Estimate a tonal range in each measured colour channel.
// The last three views test whether a feature depends on just one channel.
Mat sensorView(const Mat& aligned, int index) {
    if (aligned.type()!=CV_8UC3 || aligned.size()!=cv::Size(512,512) || index<0 || index>3)
        throw std::invalid_argument("Expected a 512px BGR crop and channel view 0..3");
    std::vector<Mat> planes;
    cv::split(smooth(aligned,1.65),planes);
    const cv::Rect face(120,155,272,267);
    for (Mat& plane : planes) {
        std::array<int,256> histogram{};
        for (int y=face.y;y<face.br().y;++y)
            for (int x=face.x;x<face.br().x;++x)
                ++histogram[plane.at<uchar>(y,x)];
        auto percentile=[&](int percent) {
            int count=0;
            for (int k=0;k<256;++k) {
                count+=histogram[k];
                if (count*100>=face.area()*percent) return k;
            }
            return 255;
        };
        const int lo=percentile(3), hi=percentile(97);
        const double gain=std::min(3.,174./std::max(1,hi-lo));
        plane.convertTo(plane,CV_8U,gain,130.-gain*.5*(hi+lo));
    }
    Mat view;
    if (index==0) cv::merge(planes,view);
    else cv::cvtColor(planes[index-1],view,cv::COLOR_GRAY2BGR);
    return view;
}

Mat phaseProposal(ov::InferRequest& req, const Mat& image, int index) {
    const auto delta=std::array<cv::Point,4>{{{-7,-5},{7,5},{-5,7},{5,-7}}}.at(index);
    Mat boosted;
    cv::addWeighted(image,2.5,smooth(image,6.),-1.5,0.,boosted);
    Mat result=offsetImage(restore(req,offsetImage(boosted,delta)),-delta);
    // Opposite edges have no generated support after reversing the shift.
    Mat mask(image.size(),CV_8U,cv::Scalar(255)), valid;
    cv::warpAffine(mask,valid,cv::Matx23d(1,0,-delta.x,0,1,-delta.y),
                   image.size(),cv::INTER_NEAREST,cv::BORDER_CONSTANT);
    image.copyTo(result,valid==0);
    return result;
}

void writeImage(const fs::path& path, const Mat& image) {
    std::vector<uchar> data;
    if (!cv::imencode(".png",image,data)) throw std::runtime_error("Encoding error");
    std::ofstream f(path,std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()),data.size());
    f.close();
    if (!f) throw std::runtime_error("Write failed");
}
} // namespace

int wmain(int argc, wchar_t** argv) try {
    const bool chromatic = argc>3 && std::wstring(argv[3])==L"--context-color";
    const bool context = chromatic || (argc>3 && std::wstring(argv[3])==L"--context");
    const bool phase = argc>3 && std::wstring(argv[3])==L"--phase-aligned";
    const bool prealigned = phase || (argc>3 && std::wstring(argv[3])==L"--aligned");
    const bool gpu = argc>3 && std::wstring(argv[3])==L"--sensor-gpu";
    const bool sensor = gpu || (argc>3 && std::wstring(argv[3])==L"--sensor-cpu");
    const int first = (prealigned || sensor || context) ? 4 : 3;
    if (argc<=first) throw std::runtime_error("probe MODELS NEW_OUTPUT [--aligned|--phase-aligned|--sensor-cpu|--sensor-gpu|--context|--context-color] IMAGE ...");
    const fs::path models(argv[1]), root(argv[2]);
    if (!fs::create_directories(root)) throw std::runtime_error("Output already exists");
    cv::setNumThreads(1);
    cv::ipp::setUseIPP(false);
    ov::Core core;
    ov::InferRequest det;
    if (!prealigned) {
        auto detector=core.read_model((models/L"scrfd_10g_bnkps.onnx").wstring());
        detector->reshape(ov::PartialShape{1,3,640,640});
        det=core.compile_model(detector,"CPU",ov::inference_num_threads(2)).create_infer_request();
    }
    auto generator=core.read_model((models/L"gfpgan-v1.4-fp32.onnx").wstring());
    std::unique_ptr<context_probe::Decoder> split;
    ov::InferRequest gen;
    if (context) {
        split=std::make_unique<context_probe::Decoder>(core,generator);
    } else {
        auto compiled=gpu ? core.compile_model(generator,"GPU",ov::hint::inference_precision(ov::element::f32))
                          : core.compile_model(generator,"CPU",ov::hint::inference_precision(ov::element::f32),
                                               ov::inference_num_threads(3));
        gen=compiled.create_infer_request();
        if (sensor)
            for (auto& name : compiled.get_property(ov::execution_devices))
                std::cout<<"generator="<<name<<std::endl;
    }
    for (int n=first;n<argc;++n) {
        std::ifstream file(fs::path(argv[n]),std::ios::binary);
        std::vector<uchar> bytes((std::istreambuf_iterator<char>(file)),{});
        if (bytes.empty()) throw std::runtime_error("Missing image");
        Mat pic=cv::imdecode(bytes,cv::IMREAD_COLOR);
        if (pic.empty()) throw std::runtime_error("Decode failed");
        if (prealigned && pic.size()!=cv::Size(512,512))
            throw std::runtime_error("Expected a 512x512 aligned crop");
        auto aligned=prealigned ? pic : alignFace(det,pic);
        auto prefix=std::to_string(n-first+1)+"-";
        writeImage(root/(prefix+"input.png"),aligned);
        if (context) {
            auto view=sensorView(aligned,0);
            if (chromatic) view=context_probe::chromatic(aligned,view);
            writeImage(root/(prefix+"guide.png"),view);
            split->run(view,[&](int index,const Mat& pic) {
                writeImage(root/(prefix+std::to_string(index)+".png"),pic);
                std::cout<<prefix<<index<<std::endl;
            });
            continue;
        }
        for (int i=0;i<4;++i) {
            Mat result;
            if (sensor) {
                const auto view=sensorView(aligned,i);
                writeImage(root/(prefix+std::to_string(i)+"-guide.png"),view);
                auto start=std::chrono::steady_clock::now();
                result=restore(gen,view);
                double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                std::cout<<"seconds "<<prefix<<i<<" "<<seconds<<std::endl;
            } else if (phase) {
                result=phaseProposal(gen,aligned,i);
            } else {
                Mat input=smooth(aligned,std::array{0.,1.8,3.2,1.8}[i]);
                if (i==3) cv::flip(input,input,1);
                result=restore(gen,input);
                if (i==3) cv::flip(result,result,1);
            }
            writeImage(root/(prefix+std::to_string(i)+".png"),result);
            std::cout<<prefix<<i<<std::endl;
        }
    }
    return 0;
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<std::endl;
    return 1;
}
