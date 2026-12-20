#include "sharp_views.h"
#include "structure_bank.h"
#include <cmath>
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <stdexcept>
#include <iostream>

namespace portrait_moments {
using namespace cv;
namespace {
Mat blurAt(const Mat &image, double sigma, double vertical = 0.) {
    Mat out;
    GaussianBlur(image, out, {}, sigma, vertical);
    return out;
}
Mat bytes(const Mat &x) {
    Mat out;
    x.convertTo(out, CV_8U);
    return out;
}
Mat mono(const Mat &y) {
    Mat out;
    cvtColor(bytes(y), out, COLOR_GRAY2BGR);
    return out;
}
Mat gray(const Mat &p) {
    Mat y;
    cvtColor(p, y, COLOR_BGR2GRAY);
    return y;
}
Mat rgbPlane(const Mat &y) {
    Mat x;
    cvtColor(y, x, COLOR_GRAY2BGR);
    return x;
}
double quantile(const Mat &x, double fraction = .5) {
    Mat copy = x.clone();
    auto first = copy.ptr<float>();
    double index = (copy.total() - 1) * fraction;
    auto at = first + static_cast<size_t>(index);
    std::nth_element(first, at, first + copy.total());
    double a = *at;
    if (index == std::floor(index))
        return a;
    return a + (*std::min_element(at + 1, first + copy.total()) - a) * (index - std::floor(index));
}

std::vector<Mat> conditions(const Mat &raw, const std::vector<Mat> &endpoints) {
    Mat x;
    raw.convertTo(x, CV_32F);
    Mat y = gray(x);
    std::vector<Mat> channels;
    split(x, channels);
    Mat b = channels[0], g = channels[1], r = channels[2];
    Rect area(138, 201, 236, 199);
    Mat delta = blurAt(cv::max(0., r - .5 * (b + g)), 3.);
    double peak = quantile(delta(area), .91);
    bool red = quantile(y(area)) < 90. && peak >= 35. && quantile(r(area)) >= 1.35 * quantile(g(area));
    Mat center;
    if (red) {
        Mat ratio;
        cv::sqrt(cv::min(1., delta / peak), ratio);
        Mat matte = 45. + 145. * ratio;
        center = mono(matte);
        if (endpoints.size() == 1) {
            // A strong cast changes the apparent eye and lip boundaries.
            // Estimate two illumination responses without inventing motion.
            Mat diff = blurAt(matte, 44., 3.) - blurAt(matte, 25.);
            Mat soft = blurAt(70. + .62 * matte - .50 * diff, 3.5);
            Mat frac = delta / (blurAt(cv::min(b, g), 4.) + 45.);
            return {center, mono(soft), mono(70. + cv::min(blurAt(frac, 4.), .9) * 127.)};
        }
    } else {
        Mat q = blurAt(y, 2.), avg = blurAt(q, 32.);
        Mat residual = q - avg, sd;
        cv::sqrt(cv::max(1., blurAt(residual.mul(residual), 32.)), sd);
        Mat base = 133. + 26. * (residual / cv::max(sd, 14.)) + .38 * (avg - quantile(avg));
        center = bytes(rgbPlane(base) + .18 * (x - rgbPlane(y)));
    }
    if (endpoints.size() == 1)
        return {center};
    Mat a, c;
    endpoints[0].convertTo(a, CV_32F);
    endpoints[1].convertTo(c, CV_32F);
    Mat pulse = blurAt(.5 * (gray(c) - gray(a)), 1.3);
    Mat edge = y - blurAt(y, 12.), scale;
    cv::sqrt(blurAt(edge.mul(edge), 10.) + 9., scale);
    Mat gain = cv::min(2., cv::max(.60, 15. / scale));
    Mat shift = rgbPlane(cv::min(32., cv::max(-32., pulse.mul(gain))));
    Mat base;
    center.convertTo(base, CV_32F);
    return {center, bytes(base - shift), bytes(base + shift)};
}
}

SharpGenerator::SharpGenerator(ov::Core &core, const std::wstring &path, const std::string &device) {
    auto net = core.read_model(path);
    if (net->inputs().size() != 1 || net->outputs().size() != 1 ||
        net->input().get_shape() != ov::Shape{1, 3, 512, 512} ||
        net->output().get_shape() != ov::Shape{1, 3, 512, 512} ||
        net->input().get_element_type() != ov::element::f32 ||
        net->output().get_element_type() != ov::element::f32)
        throw std::runtime_error("Expected the float32 GFPGAN 1.4 graph.");
    // Cut once at the style code and the seven pairs of spatial conditions.
    // The input graph and weights on disk remain unchanged.
    std::vector<std::string> names{"/network/Reshape_1_output_0"};
    std::vector<ov::Shape> shapes{{1, 16, 512}};
    for (size_t i = 0; i < 7; ++i) {
        for (std::string kind : {"scale", "shift"}) {
            auto prefix = "condition_" + kind + "." + std::to_string(i);
            names.push_back("/network/" + prefix + "/" + prefix + ".2/Conv_output_0");
            shapes.push_back({1, i < 4 ? 256u : 256u >> (i - 3), 8u << i, 8u << i});
        }
    }
    ov::OutputVector ports;
    ov::ParameterVector params;
    auto nodes = net->get_ordered_ops();
    for (size_t i = 0; i < names.size(); ++i) {
        for (const auto &node : nodes)
            for (auto port : node->outputs()) {
                if (port.get_names().count(names[i]))
                    ports.push_back(port);
            }
        if (ports.size() != i + 1 || ports[i].get_shape() != shapes[i] ||
            ports[i].get_element_type() != ov::element::f32)
            throw std::runtime_error("Unsupported GFPGAN feature tensor: " + names[i]);
        params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shapes[i]));
    }
    auto input = net->get_parameters();
    for (size_t i = 0; i < ports.size(); ++i)
        ports[i].replace(params[i]->output(0));
    auto compile = [&](const std::shared_ptr<ov::Model> &graph) {
        ov::AnyMap options{ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                           ov::hint::inference_precision(ov::element::f32)};
        if (device == "CPU")
            options.emplace(ov::inference_num_threads.name(), 3);
        auto compiled = core.compile_model(graph, device, options);
        auto devices = compiled.get_property(ov::execution_devices);
        if (devices.empty() ||
            !std::ranges::all_of(devices, [&](const auto &s) { return s.starts_with(device); }))
            throw std::runtime_error("Unexpected generator device.");
        std::cout << graph->get_friendly_name() << " device=" << devices[0] << '\n';
        return compiled.create_infer_request();
    };
    encoder = compile(std::make_shared<ov::Model>(ports, input, "encoder"));
    decoder = compile(std::make_shared<ov::Model>(net->get_results(), params, "decoder"));
}

SharpGenerator::Features SharpGenerator::encode(const Mat &image) {
    auto tensor = encoder.get_input_tensor();
    Mat blob = dnn::blobFromImage(image, 1. / 127.5, {}, Scalar::all(127.5), true);
    std::copy_n(blob.ptr<float>(), tensor.get_size(), tensor.data<float>());
    encoder.infer();
    Features features;
    for (size_t i = 0; i < 15; ++i) {
        auto t = encoder.get_output_tensor(i);
        features.emplace_back(t.get_element_type(), t.get_shape());
        t.copy_to(features.back());
    }
    return features;
}

Mat SharpGenerator::decode(const Features &features) {
    for (size_t i = 0; i < features.size(); ++i)
        decoder.set_input_tensor(i, features[i]);
    decoder.infer();
    auto data = decoder.get_output_tensor();
    std::vector<Mat> channels;
    for (int i = 2; i >= 0; --i) {
        Mat plane(512, 512, CV_32F, data.data<float>() + i * 512 * 512);
        if (!checkRange(plane))
            throw std::runtime_error("Invalid generator output.");
        channels.push_back(bytes((plane + 1.) * 127.5));
    }
    Mat result;
    merge(channels, result);
    return result;
}

std::vector<Mat> SharpGenerator::generate(const Mat &raw, const std::vector<Mat> &exposure,
                                          bool endpointsOnly) {
    if (raw.size() != Size(512, 512) || raw.type() != CV_8UC3 || exposure.empty() || exposure.size() > 2)
        throw std::invalid_argument("Expected one aligned crop and one or two internal views.");
    auto guides = conditions(raw, exposure);
    // The projection needs only the two direct endpoints. Keep the full
    // illumination family when a single red exposure produces three guides.
    if (endpointsOnly && exposure.size() == 2)
        return {decode(encode(guides[1])), decode(encode(guides[2]))};
    auto center = encode(guides[0]);
    std::vector<Mat> pics{decode(center)};
    if (guides.size() == 1)
        return pics;
    auto left = encode(guides[1]), right = encode(guides[2]);
    pics.push_back(decode(left));
    pics.push_back(decode(right));
    for (float sign : {-1.f, 1.f}) {
        Features adjusted = center;
        // Vary directional structure but keep the last two high-resolution scales fixed.
        for (size_t i = 0; i < 11; ++i) {
            const float gain = sign * .5f * ((i > 0 && i < 7) ? 1.8f : 1.25f);
            adjusted[i] = ov::Tensor(ov::element::f32, center[i].get_shape());
            auto dst = adjusted[i].data<float>(), m = center[i].data<float>(), a = left[i].data<float>(),
                 b = right[i].data<float>();
            for (size_t j = 0; j < center[i].get_size(); ++j)
                dst[j] = m[j] + gain * (b[j] - a[j]);
        }
        pics.push_back(decode(adjusted));
    }
    return pics;
}

// Use soft strokes as a condition only. No stroke is painted on a decoded image.
Mat expressionGuide(const Mat& raw, int mode) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || mode<0 || mode>2)
        throw std::invalid_argument("Expected a 512px portrait and expression 0..2.");
    Mat f;
    raw.convertTo(f,CV_32F);
    const Mat y=gray(f);
    const Rect face(136,190,240,215);
    const double lo=quantile(y(face),.03), hi=quantile(y(face),.97);
    const double gain=std::clamp(112./std::max(1.,hi-lo),.65,2.2);
    const Mat exposure=(y-.5*(lo+hi))*gain+140.;
    Mat tone=blurAt(.82*exposure+.18*blurAt(exposure,18.),1.6);
    // A measured dark line can hide an open eye or describe the lid itself.
    // Fit centres from the valleys at two scales, bounding shifts under glare.
    Mat valleys=blurAt(tone,13.)-blurAt(tone,3.);
    auto center=[&](Point ref,int width,int height) {
        Point2d sum;
        double mass=0.;
        for (int j=-height; j<=height; ++j)
            for (int i=-width; i<=width; ++i) {
                double weight=std::max(0.f,valleys.at<float>(ref.y+j,ref.x+i));
                weight=weight*weight*std::exp(-1.6*(double(i*i)/(width*width)+double(j*j)/(height*height)));
                sum+=Point2d(i,j)*weight;
                mass+=weight;
            }
        return Point2d(ref)+sum*(1./(100.+mass));
    };
    const Point2d a=center({193,240},44,24), b=center({319,240},44,24), lips=center({256,373},57,28);
    if (mode) {
        const bool open=mode==1;
        if (!open) {
            // A bright isolated patch can be a specular reflection. Limit it
            // only for this hypothesis, leaving the other observations intact.
            const Mat floor=blurAt(tone,11.);
            for (int j=170; j<300; ++j) for (int i=100; i<412; ++i) {
                const float mask=std::clamp((65.f-std::abs(j-235))/19.f,0.f,1.f)*
                                 std::clamp((156.f-std::abs(i-256))/26.f,0.f,1.f);
                float& value=tone.at<float>(j,i);
                value-=mask*std::max(0.f,value-floor.at<float>(j,i)-10.f);
            }
        }
        auto square=[](double x){return x*x;};
        auto kernel=[&](double x){return std::exp(-.5*square(x));};
        for (const auto& eye : {a,b}) {
            const double direction=eye.x<256 ? -1.:1.;
            for (int j=147; j<305; ++j) for (int i=110;i<402;++i) {
                double u=(i-eye.x)/(open ? 26. : 24.);
                if (std::abs(u)>2.6) continue;
                double v=j-eye.y+direction*u*1.7;
                double arc=std::max(0.,1.-u*u);
                double aperture=open ? 6.5:1.5;
                double top=-aperture*arc;
                double bottom=(open ? 4.0:1.8)*arc;
                double window=kernel(u/.96)*kernel(v/13.);
                float& value=tone.at<float>(j,i);
                double mix=.82*window;
                double white=std::clamp((1.-std::abs(u))*5.,0.,1.)*
                             std::clamp(std::min(v-top,bottom-v)*.56,0.,1.);
                double iris=kernel((u-.08)/.23)*kernel(v/5.);
                double shape=147.+49.*white-(open ? 99.:38.)*iris
                    -59.*kernel((v-top)/1.65)*kernel(u/.87)
                    -23.*kernel((v-bottom)/1.55)*kernel(u/.85)
                    -20.*kernel((v-top+5.)/1.4);
                value=static_cast<float>(value+mix*(shape-value)
                         -22.*kernel(u/1.06)*kernel((v+28.-3.5*u*u)/4.2));
            }
        }
        for (int j=321;j<433;++j) for (int i=152;i<360;++i) {
            double u=(i-lips.x)/(open ? 49.:41.);
            double v=j-lips.y+(open ? 7. : 1.5)*u*u;
            double arc=std::max(0.,1.-u*u);
            double shape=135.-48.*kernel(v/2.)-25.*kernel((v+5.*arc)/3.)
                        +16.*kernel((v-8.*arc)/3.);
            if (open) shape+=arc*(86.*kernel((v+1.)/2.8)-38.*kernel((v-4.)/2.));
            float& value=tone.at<float>(j,i);
            value+=static_cast<float>(.72*kernel(u/.84)*kernel(v/11.)*(shape-value));
        }
    }
    Mat chroma=f-rgbPlane(y);
    return bytes(rgbPlane(tone)+cv::max(-12.,cv::min(12.,.25*chroma)));
}

std::vector<SharpView> SharpGenerator::expressions(const Mat& raw, std::vector<Mat>* audit) {
    std::vector<SharpView> views;
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512)) throw std::invalid_argument("Expected a 512px portrait.");
    Mat x;
    raw.convertTo(x,CV_32F);
    Mat y=gray(x);
    const Rect face(136,190,240,215);
    double gain=std::clamp(125./std::max(1.,quantile(y(face),.97)-quantile(y(face),.03)),.76,1.80);
    Mat base=140.+gain*(y-quantile(y(face)));
    Mat color=.35*(x-rgbPlane(y));
    if (audit) audit->clear();
    std::array<SharpView,3> valid{};
    for (int id : {0,1,2}) {
        Mat guide=expressionGuide(raw,id);
        Mat result=decode(encode(guide)), f;
        result.convertTo(f,CV_32F);
        Mat z=gray(f);
        Mat fine=z-blurAt(z,1.7), mid=blurAt(z,1.7)-blurAt(z,7.);
        Mat original=base-blurAt(base,7.);
        SharpView chosen{result};
        chosen.hypothesis=id;
        if (!assessStructure(raw,chosen) || chosen.detail<1.6) chosen={};
        for (double w : {1.,.66,.38,.20}) {
            if (!chosen.image.empty()) break;
            Mat predicted=base+w*(mid-original)+fine;
            SharpView next{bytes(rgbPlane(predicted)+.6*color+.4*(f-rgbPlane(z)))};
            next.hypothesis=id;
            if (!assessStructure(raw,next) || next.detail<1.6) continue;
            chosen=next;
            break;
        }
        if (audit) {
            audit->push_back(guide);
            audit->push_back(result);
        }
        valid[id]=chosen;
    }
    // When both eyes lie in deep shadow, the unconditioned decode can
    // reproduce the clipping instead of resolving either lid.
    const auto dark=[&](int x0) {
        const Mat eye=y(Rect(x0-37,229,74,22));
        return quantile(eye,.60)<38. && quantile(eye,.10)<18.;
    };
    const bool shadow=dark(193)&&dark(319);
    for (int id : (shadow ? std::array{1,2,0} : std::array{0,1,2})) {
        const auto& chosen=valid[id];
        if (chosen.image.empty()) continue;
        if (std::ranges::all_of(views,[&](const auto& v){return differentShutterViews(chosen.image,v.image);}))
            views.push_back(chosen);
    }
    return views;
}
}
