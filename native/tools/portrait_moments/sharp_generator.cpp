#include "sharp_views.h"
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
}
