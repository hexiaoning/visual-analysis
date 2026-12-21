#include "sharp_views.h"
#include "observation_window.h"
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

// Compare the first prediction after blur with the actual conditioning
// image. Limit the response of flat areas and exclude reflected borders.
static Mat residualGuide(const Mat& input,const Mat& draft,const Mat& valid) {
    Mat f,g;
    input.convertTo(f,CV_32F);
    draft.convertTo(g,CV_32F);
    const Mat obs=gray(f), predicted=blurAt(gray(g),5.);
    auto residual=[&](double low,double high,double floor)->Mat{
        const Mat a=blurAt(obs,low)-blurAt(obs,high);
        const Mat b=blurAt(predicted,low)-blurAt(predicted,high);
        Mat sa,sb;
        cv::sqrt(blurAt(a.mul(a),16.)+floor*floor,sa);
        cv::sqrt(blurAt(b.mul(b),16.)+floor*floor,sb);
        Mat w=cv::min(1.,cv::max(0.,(sa-floor)/floor));
        return w.mul(a/sa-b/sb);
    };
    Mat delta=residual(3.,16.,4.)*18.+residual(2.,7.,2.5)*12.;
    delta-=blurAt(delta,16.);
    Mat weight=Mat::zeros(valid.size(),CV_32F);
    ellipse(weight,Point(256,294),Size(137,139),0,0,360,Scalar(1),FILLED);
    weight.setTo(0,valid==0);
    weight=blurAt(weight,10.);
    weight.setTo(0,valid==0);
    return bytes(f+rgbPlane(weight.mul(cv::min(42.,cv::max(-42.,delta)))));
}
std::vector<SharpView> SharpGenerator::residualViews(const Mat& raw) {
    if(raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected an aligned BGR portrait.");
    const Mat guide=conditions(raw,{raw}).front();
    const Mat first=decode(encode(guide));
    return residualPortraits(raw,first,[&]{
        const Mat second=residualGuide(guide,first,observationWindow(raw).valid);
        return decode(encode(second));
    });
}

std::vector<SharpView> SharpGenerator::featureViews(const Mat& raw) {
    if(raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected an aligned BGR portrait.");
    // Only the central lighting response is used in each orientation.
    // Avoid decoding the unused exposure sweep on strongly red inputs.
    auto central=[&](const Mat& input){
        return decode(encode(conditions(input,{input}).front()));
    };
    Mat primary=central(raw),mirror;
    flip(raw,mirror,1);
    Mat alternate=central(mirror);
    flip(alternate,alternate,1);
    return featureAnchors(raw,primary,alternate);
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
namespace {
Point2d centre(const FacePoints& p, int start, int count) {
    Point2d c;
    for (int j=0;j<count;++j) c+=p[start+j];
    return c*(1./count);
}
}

bool reliableExpressionPose(const FacePoints& a, const FacePoints& b) {
    for (const auto* points : {&a,&b}) {
        const auto& p=*points;
        for (const auto& pt:p)
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) return false;
        const auto left=centre(p,60,8), right=centre(p,68,8), mouth=centre(p,76,12);
        const auto d=right-left;
        if (d.x<87. || d.x>162. || std::abs(d.y)>.32*d.x) return false;
        const Point2d u=d*(1./norm(d)), v(-u.y,u.x);
        const auto offset=mouth-(left+right)*.5;
        const double yaw=(p[54]-(left+right)*.5).dot(u);
        if (std::abs(yaw)>.39*norm(d) || std::abs(offset.dot(u))>.39*norm(d) ||
            offset.dot(v)<80. || offset.dot(v)>179.) return false;
        for (int j : {60,68,76}) {
            const auto span=p[j+(j==76 ? 6:4)]-p[j];
            const double width=span.dot(u);
            if (width<(j==76 ? 44.:22.) || width>(j==76 ? 152.:82.) ||
                std::abs(span.dot(v))>.44*width) return false;
        }
    }
    for (int j : {60,64,68,72,76,82,54})
        if (norm(a[j]-b[j])>13.) return false;
    return true;
}

static Mat guidedExpression(const Mat& raw, int mode, const FacePoints* pose) {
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
    const Point2d a=pose ? centre(*pose,60,8) : center({193,240},44,24);
    const Point2d b=pose ? centre(*pose,68,8) : center({319,240},44,24);
    const Point2d lips=pose ? centre(*pose,88,8) : center({256,373},57,28);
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
        for (int side : {0,1}) {
            const auto& eye=side ? b : a;
            const int start=side ? 68:60;
            const Point2d span=pose ? (*pose)[start+4]-(*pose)[start] : Point2d(50,0);
            const double length=norm(span);
            const Point2d axis=span*(1./length);
            const double direction=eye.x<256 ? -1.:1.;
            for (int j=pose ? 76:147; j<(pose ? 365:305); ++j)
            for (int i=pose ? 45:110;i<(pose ? 467:402);++i) {
                const Point2d offset=Point2d(i,j)-eye;
                double u=offset.dot(axis)/(length*(open ? .52:.48));
                if (std::abs(u)>2.6) continue;
                double v=axis.cross(offset)+(pose ? 0.:direction*u*1.7);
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
        const Point2d span=pose ? (*pose)[82]-(*pose)[76] : Point2d(100,0);
        const double length=norm(span);
        const Point2d axis=span*(1./length);
        for (int j=pose ? 250:321;j<(pose ? 490:433);++j)
        for (int i=pose ? 54:152;i<(pose ? 458:360);++i) {
            const Point2d offset=Point2d(i,j)-lips;
            double u=offset.dot(axis)/(length*(open ? .49:.41));
            double v=axis.cross(offset)+(open ? 7. : 1.5)*u*u;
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

Mat expressionGuide(const Mat& raw, int mode) {
    return guidedExpression(raw,mode,nullptr);
}

Mat anchorExposure(const Mat& raw, const Mat& generated, double scale) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || generated.size()!=raw.size() ||
        generated.type()!=raw.type() || !(scale>=2. && scale<=12.))
        throw std::invalid_argument("Invalid portrait exposure inputs.");
    Mat f,h;
    raw.convertTo(f,CV_32F);
    generated.convertTo(h,CV_32F);
    const Mat y=gray(f), z=gray(h);
    const Rect region(134,180,242,219);
    const Mat a=blurAt(y,4.)-blurAt(y,16.), b=blurAt(z,4.)-blurAt(z,16.);
    const double gain=std::clamp(a(region).dot(b(region))/(b(region).dot(b(region))+region.area()),.3,1.3);
    const Mat mid=blurAt(z,1.6);
    Mat high=z-mid;
    // Retain the observation's low frequencies and chromaticity. Predict
    // only the bands that could have been attenuated by blur.
    Mat luma=blurAt(y,scale)+gain*(mid-blurAt(z,scale))+std::max(.73,gain)*high;
    return bytes(f+rgbPlane(luma-y));
}

// Preserve the bright observation as a second interpretation. A highlight
// by itself does not establish whether a frame or lens is present.
static Mat highlightGuide(const Mat& raw) {
    Mat f;
    raw.convertTo(f,CV_32F);
    const Mat y=blurAt(gray(f),1.65), low=blurAt(y,30.);
    Scalar mu,sd;
    meanStdDev(y(Rect(126,174,260,235)),mu,sd);
    const Mat global=134.+std::clamp(39./std::max(1.,sd[0]),.70,2.7)*(y-mu[0]);
    const Mat high=y-low;
    Mat energy;
    sqrt(blurAt(high.mul(high),30.)+100.,energy);
    const Mat local=130.+25.*(high/energy)+.54*(low-mu[0]);
    return bytes(rgbPlane(.52*global+.48*local)+.21*(f-rgbPlane(y)));
}

static Mat highlightTone(const Mat& raw,const Mat& draft) {
    Mat f,h;
    raw.convertTo(f,CV_32F);
    draft.convertTo(h,CV_32F);
    const Mat y=gray(f), z=gray(h);
    const Mat a=blurAt(y,4.)-blurAt(y,17.), b=blurAt(z,4.)-blurAt(z,17.);
    Mat cross,energy;
    blur(a.mul(b),cross,{55,55});
    blur(b.mul(b),energy,{55,55});
    Mat gain=(cross+5.)/(energy+6.);
    cv::min(gain,1.30,gain);
    cv::max(gain,.28,gain);
    gain=blurAt(gain,5.);
    Mat fine;
    cv::min(gain,.95,fine);
    cv::max(fine,.72,fine);
    const Mat mid=blurAt(z,2.1);
    const Mat value=blurAt(y,12.)+gain.mul(mid-blurAt(z,12.))+fine.mul(z-mid);
    return bytes(rgbPlane(value)+blurAt(f-rgbPlane(y),3.2));
}

bool retainHighlight(const Mat& raw,const Mat& draft,std::vector<SharpView>& views) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) ||
        draft.type()!=raw.type() || draft.size()!=raw.size())
        throw std::invalid_argument("Expected a registered highlight draft.");
    if (views.size()>=8) return false;
    SharpView v{highlightTone(raw,draft)};
    if (!assessStructure(raw,v) || v.detail<1.60) return false;
    if (!std::ranges::all_of(views,[&](const auto& other) {
            return other.hypothesis!=60 && differentAppearance(v.image,other.image);
        })) return false;
    v.hypothesis=60;
    views.push_back(v);
    return true;
}

static Mat compactReflection(const Mat& y) {
    const Rect eyes(126,195,261,77);
    const Mat floor=blurAt(y,14.);
    Mat labels,stats,centers;
    const Mat bright=(y(eyes)>223.) & (y(eyes)-floor(eyes)>28.);
    const int count=connectedComponentsWithStats(bright,labels,stats,centers);
    Mat invalid=Mat::zeros(y.size(),CV_8U);
    int area=0;
    for (int i=1;i<count;++i) {
        const int size=stats.at<int>(i,CC_STAT_AREA);
        if (size<24 || size>1100 || stats.at<int>(i,CC_STAT_WIDTH)>48 ||
            stats.at<int>(i,CC_STAT_HEIGHT)>40) continue;
        invalid(eyes).setTo(255,labels==i);
        area+=size;
    }
    return area>0 && area<=1600 ? invalid : Mat{};
}

// Estimate only the underlying smooth observation inside a compact reflection.
// The missing area must not contribute to the evidence for a generated face.
Mat reflectedObservation(const Mat& raw, Mat& missing) {
    if (raw.size()!=Size(512,512) || raw.type()!=CV_8UC3)
        throw std::invalid_argument("Expected a registered BGR portrait.");
    Mat f;
    raw.convertTo(f,CV_32F);
    const Mat y=gray(f);
    const Mat peaks=compactReflection(y);
    missing.release();
    if (peaks.empty()) return {};
    dilate(peaks,missing,getStructuringElement(MORPH_ELLIPSE,{11,11}));
    if (countNonZero(missing)>3600) { missing.release(); return {}; }
    Mat rim;
    dilate(missing,rim,getStructuringElement(MORPH_ELLIPSE,{37,37}));
    std::vector<Point> samples,targets;
    findNonZero(missing,targets);
    for (int j=172;j<295;j+=3) for (int i=103;i<410;i+=3) {
        if (!missing.at<uchar>(j,i) && rim.at<uchar>(j,i)) samples.emplace_back(i,j);
    }
    if (samples.size()<24 || samples.size()>950) { missing.release(); return {}; }
    // A short-scale radial component fits edges, a broader horizontal
    // component continues lid contours. Include a constant illumination term.
    auto kernel=[](Point p,Point q) {
        const auto d=p-q;
        const double u=d.x*d.x,v=d.y*d.y;
        return .58*std::exp(-u/450.-v/112.)+.42*std::exp(-(u+v)/80.)+1.;
    };
    const int n=static_cast<int>(samples.size());
    Mat gram(n,n,CV_64F),b(n,3,CV_64F),weights;
    for (int i=0;i<n;++i) {
        for (int c=0;c<3;++c) b.at<double>(i,c)=raw.at<Vec3b>(samples[i])[c];
        for (int j=0;j<n;++j) gram.at<double>(i,j)=kernel(samples[i],samples[j]);
        gram.at<double>(i,i)+=.05;
    }
    if (!solve(gram,b,weights,DECOMP_CHOLESKY)) { missing.release(); return {}; }
    Mat result=raw.clone();
    for (auto p:targets) {
        Vec3d value{};
        for (int i=0;i<n;++i) {
            const double w=kernel(samples[i],p);
            for (int c=0;c<3;++c) value[c]+=w*weights.at<double>(i,c);
        }
        result.at<Vec3b>(p)=Vec3b(value);
    }
    return result;
}

// Check normalized band-pass responses outside the detected layer. A
// candidate cannot gain support just by copying the glare or the filled hole.
double visibleAgreement(const Mat& raw,const Mat& portrait,const Mat& missing) {
    if (raw.size()!=Size(512,512) || raw.type()!=CV_8UC3 || portrait.size()!=raw.size() ||
        portrait.type()!=raw.type() || missing.size()!=raw.size() || missing.type()!=CV_8U)
        throw std::invalid_argument("Expected a portrait pair and an exclusion mask.");
    Mat usable=missing==0, known;
    usable.convertTo(known,CV_32F,1./255.);
    const Mat nearMass=blurAt(known,4.),farMass=blurAt(known,16.);
    auto feature=[&](const Mat& image)->Mat {
        Mat v;
        gray(image).convertTo(v,CV_32F);
        v=v.mul(known);
        return blurAt(v,4.)/cv::max(.01,nearMass)-blurAt(v,16.)/cv::max(.01,farMass);
    };
    const Mat a=feature(raw), b=feature(portrait);
    double sum=0.;
    for (auto r:{Rect(139,209,108,62),Rect(265,209,108,62),Rect(208,271,96,76),Rect(181,336,150,74)}) {
        const Mat m=usable(r);
        if (countNonZero(m)<.65*r.area()) return 0.;
        Scalar ma,mb,sa,sb;
        meanStdDev(a(r),ma,sa,m);
        meanStdDev(b(r),mb,sb,m);
        if (std::min(sa[0],sb[0])<.5) return 0.;
        double corr=mean((a(r)-ma[0]).mul(b(r)-mb[0]),m)[0]/(sa[0]*sb[0]);
        if (corr<.75) return 0.;
        sum+=.25*corr;
    }
    return std::min(sum,1.);
}

bool retainLayer(const Mat& raw,const Mat& missing,SharpView v,std::vector<SharpView>& views) {
    if (views.size()>=8 || v.hypothesis!=60) return false;
    if (!std::ranges::all_of(views,[&](const auto& other){
            return other.hypothesis!=61 && differentAppearance(v.image,other.image);
        })) return false;
    v.support=visibleAgreement(raw,v.image,missing);
    if (v.support<.85) return false;
    v.hypothesis=61;
    views.push_back(v);
    return true;
}

// Use the same guide without synthesizing an extra appearance. A high
// frequency refinement can still move a feature, so test it in both directions.
bool preferVisibleDetail(SharpView& current,const SharpView& trial) {
    if (current.hypothesis!=32 || trial.hypothesis!=60 ||
        !(trial.replay>current.replay && trial.detail>current.detail && trial.support>=.85) ||
        differentAppearance(current.image,trial.image)) return false;
    current=trial;
    current.hypothesis=62;
    return true;
}

void SharpGenerator::refineSingle(const Mat& raw,std::vector<SharpView>& views) {
    if (views.size()!=1 || views.front().hypothesis!=32) return;
    bool glare=false;
    diffusePortrait(raw,&glare);
    if (glare) return;
    std::vector<SharpView> trial;
    if (retainHighlight(raw,decode(encode(highlightGuide(raw))),trial))
        preferVisibleDetail(views.front(),trial.front());
}

void SharpGenerator::appendLayers(const Mat& raw,std::vector<SharpView>& views) {
    if (views.size()>=8) return;
    Mat missing;
    const Mat clear=reflectedObservation(raw,missing);
    if (!clear.empty()) {
        std::vector<SharpView> drafts;
        if (retainHighlight(clear,decode(encode(highlightGuide(clear))),drafts))
            retainLayer(raw,missing,drafts.front(),views);
    }
    // The bright patch could also be real. Do not add a second version
    // if the only change is how the reflection itself was rendered.
    appendHighlight(raw,views);
}

void SharpGenerator::appendHighlight(const Mat& raw,std::vector<SharpView>& views) {
    if (views.size()>=8) return;
    bool glare=false;
    diffusePortrait(raw,&glare);
    if (glare) retainHighlight(raw,decode(encode(highlightGuide(raw))),views);
}

Mat conditionedGuide(const Mat& raw, const Mat& phase, bool limitReflection) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) ||
        phase.type()!=raw.type() || phase.size()!=raw.size())
        throw std::invalid_argument("Expected aligned observation and predicted phase.");
    Mat f,p;
    raw.convertTo(f,CV_32F);
    phase.convertTo(p,CV_32F);
    const Mat y=gray(f), z=gray(p);
    const Rect face(136,190,240,215);
    const double lo=quantile(y(face),.03), hi=quantile(y(face),.97);
    const double gain=std::clamp(112./std::max(1.,hi-lo),.65,2.2);
    // Keep the measured lighting. Only pass the phase change in the
    // frequency band between broad shading and the finest ringing.
    Mat delta=blurAt(z-y,1.35)-blurAt(z-y,13.);
    Mat local=blurAt(y,8.);
    Mat tone=blurAt(y,1.4)+cv::max(-26.,cv::min(26.,delta));
    if (limitReflection) {
        // A small bright patch can come from the screen or a lens. In one
        // hypothesis soften its core and the double edge of the phase estimate.
        // The measured input and the other guides are never overwritten.
        const Rect eyes(126,195,261,77);
        Mat base=blurAt(y,14.);
        Mat peaks=Mat::zeros(y.size(),CV_32F);
        Mat bright=(y(eyes)>223.) & (y(eyes)-base(eyes)>28.);
        if (countNonZero(bright)>=24) {
            peaks(eyes).setTo(1.f,bright);
            Mat support=blurAt(peaks,9.);
            Mat weight=cv::min(1.,10.*support);
            Mat excess=cv::max(0.,tone-base-6.);
            tone-=weight.mul(excess);
            const float strength=.42f;
            tone=blurAt(y,1.4)*(1.f-strength)+strength*tone;
            tone-=weight.mul(cv::max(0.,tone-base-8.));
        }
    }
    for (int j=0;j<tone.rows;++j) for (int i=0;i<tone.cols;++i) {
        double value=tone.at<float>(j,i);
        const double ref=local.at<float>(j,i);
        // Saturated reflections and black clipping are not reliable lines.
        const double contrast=std::clamp((value-ref)*gain,-70.,70.);
        const double level=gain*(ref-.5*(lo+hi));
        tone.at<float>(j,i)=static_cast<float>(138.+94.*std::tanh(level/100.)+.86*contrast);
    }
    return bytes(rgbPlane(tone)+cv::max(-12.,cv::min(12.,.25*(f-rgbPlane(y)))));
}

// Estimate an alternate illumination only for generation. Recheck the
// generated portrait against the unmodified photograph in conditioned().
Mat diffusePortrait(const Mat& raw, bool* glare) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected a 512px portrait.");
    Mat f;
    raw.convertTo(f,CV_32F);
    const Mat y=gray(f);
    Mat out=f.clone();
    Mat invalid=compactReflection(y);
    const bool compact=!invalid.empty();
    if (glare) *glare=compact;
    if (compact) {
        dilate(invalid,invalid,getStructuringElement(MORPH_ELLIPSE,{17,17}));
        Mat weight;
        invalid.convertTo(weight,CV_32F,1./255.);
        const Mat known=1.f-weight;
        const Mat estimate=blurAt(f.mul(rgbPlane(known)),13.) /
                           rgbPlane(cv::max(.01,blurAt(known,13.)));
        const Mat mix=rgbPlane(blurAt(weight,3.));
        out+=mix.mul(estimate-out);
    }
    // In a clipped dark patch different channels may still contain signal.
    // Compress their range before combining them, and reduce color cast.
    const Rect mid(145,217,220,48);
    if (quantile(y(mid),.03)<12. && quantile(y(mid),.90)>32.) {
        std::vector<Mat> channels;
        split(out,channels);
        Mat leading;
        cv::max(channels[0],channels[1],leading);
        cv::max(leading,channels[2],leading);
        Mat base=gray(out), lifted;
        cv::sqrt(255.*(.55*base+.45*leading),lifted);
        out=rgbPlane(lifted)+.24*(out-rgbPlane(base));
    }
    return bytes(out);
}

// On a reflection, try one interpretation without a continuous rim. Soften
// the surrounding band in eye coordinates before placing the lid guides.
// This is a prior for synthesis only, never the image used for scoring.
static Mat softOrbitGuide(const Mat& source, const FacePoints& points) {
    const auto a=centre(points,60,8), b=centre(points,68,8);
    const double distance=norm(b-a);
    if (distance<40.) return source;
    const Point2d axis=(b-a)*(1./distance);
    const auto mid=(a+b)*.5;
    Mat f;
    source.convertTo(f,CV_32F);
    const Mat smooth=blurAt(f,.14*distance);
    for (int j=0;j<f.rows;++j) for (int i=0;i<f.cols;++i) {
        const auto offset=(Point2d(i,j)-mid)*(1./distance);
        const double u=std::abs(axis.dot(offset)), v=axis.cross(offset);
        const double mask=std::clamp((1.02-u)/.25,0.,1.)*
                          std::clamp((.34-std::abs(v+.025))/.15,0.,1.);
        auto& pixel=f.at<Vec3f>(j,i);
        pixel+=(smooth.at<Vec3f>(j,i)-pixel)*float(.94*mask);
    }
    return bytes(f);
}

static bool expressionPose(const Mat& raw, ov::InferRequest& geometry, FacePoints& p) {
    FacePoints a{},b{};
    const bool pose=sampleFacePoints(raw,geometry,Vec3f(.8f,0,0),a) &&
                    sampleFacePoints(raw,geometry,Vec3f(.74f,0,0),b) && reliableExpressionPose(a,b);
    for (size_t j=0;j<p.size();++j) p[j]=(a[j]+b[j])*.5;
    return pose;
}

static std::vector<SharpView> selectConditioned(const std::vector<SharpView>& pool);

std::vector<SharpView> SharpGenerator::conditioned(const Mat& raw, const PhaseTrace& trace,
                                                   std::vector<Mat>* audit, ov::InferRequest* geometry, bool optical, bool fusion, bool resolved, bool adaptive) {
    if (audit) audit->clear();
    std::vector<SharpView> pool;
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected an aligned 512px observation.");
    Mat eye;
    gray(raw(Rect(145,217,220,48))).convertTo(eye,CV_32F);
    const bool shadow=quantile(eye,.03)<12.;
    FacePoints points{};
    const bool pose=geometry && expressionPose(raw,*geometry,points);
    // Compare both families in one graph. An early, nearly neutral result
    // can otherwise exclude two different plausible expressions.
    bool glare=false;
    const Mat diffuse = optical ? diffusePortrait(raw,&glare) : raw;
    const Mat soft = glare && pose ? softOrbitGuide(diffuse,points) : diffuse;
    const bool changed = optical && norm(diffuse,raw,NORM_INF)>0.;
    std::vector<SharpView> control;
    std::vector<Mat> motionDrafts, neuralDrafts;
    // The neutral and expression drafts follow central predictions. Guides
    // conditioned on exposure endpoints stay with their original endpoint.
    constexpr int slots[]={1,0,3,1,2};
    if (fusion && audit)
        for (const auto& v : trace.views) audit->push_back(v.image);
    for (int id=0;id<(pose ? 5:3);++id) {
        Mat guide;
        const Mat& source=(changed && id>=2) ? diffuse:raw;
        if (id>=3) guide=guidedExpression(soft,id-2,&points);
        else if (changed && id==2) guide=expressionGuide(source,0);
        else if (id==0) guide=expressionGuide(raw,0);
        else guide=conditionedGuide(raw,trace.views[id==1 ? 0:3].image,id==2);
        Mat draft=decode(encode(guide));
        if (audit) {
            audit->push_back(guide);
            audit->push_back(draft);
        }
        for (double scale : {0.,7.,4.5,3.2}) {
            if (!shadow && scale==0.) continue;
            SharpView view{scale==0. ? draft : anchorExposure(source,draft,scale)};
            if (!assessStructure(raw,view) || view.detail<1.6) continue;
            view.hypothesis=id;
            control.push_back(view);
            break;
        }
        const SharpView* prior=(!control.empty() && control.back().hypothesis==id) ? &control.back() : nullptr;
        if (fusion || resolved) {
            const Mat& phase=trace.views[slots[id]].image;
            SharpView fused{fusePhaseDetail(phase,draft)};
            if (resolved) {
                motionDrafts.push_back(fused.image);
                neuralDrafts.push_back(draft);
                continue;
            }
            if (audit) audit->push_back(fused.image);
            if (assessStructure(raw,fused) && fused.detail>=std::max(1.8,prior ? .65*prior->detail : 0.)) {
                fused.hypothesis=id+5;
                pool.push_back(fused);
                continue;
            }
        }
        if (prior) pool.push_back(*prior);
    }
    if (resolved) return resolveTexture(raw,selectConditioned(control),motionDrafts,neuralDrafts,adaptive);
    if (fusion && audit) {
        for (const auto& view : selectConditioned(control)) {
            audit->push_back(view.image);
            std::cout << "control=" << view.hypothesis << " agreement=" << view.replay
                      << " detail=" << view.detail << '\n';
        }
    }
    return selectConditioned(pool);
}

static std::vector<SharpView> selectConditioned(const std::vector<SharpView>& pool) {
    std::vector<unsigned> edges(pool.size());
    std::vector<double> quality;
    for (size_t i=0;i<pool.size();++i) {
        quality.push_back(pool[i].replay+.025*std::min(4.,pool[i].detail));
        for (size_t j=0;j<i;++j) if (differentShutterViews(pool[i].image,pool[j].image)) {
            const auto gap=localAppearanceResiduals(pool[i].image,pool[j].image);
            if (std::count_if(gap.begin(),gap.end(),[](double x){return x>=.18;})<2) continue;
            edges[i]|=1u<<j;
            edges[j]|=1u<<i;
        }
    }
    std::vector<SharpView> out;
    for (auto i : compatibleSet(edges,quality)) out.push_back(pool[i]);
    return out;
}

static const std::array<Rect,3> textureRegions{
    Rect(151,217,82,48),Rect(279,217,82,48),Rect(188,345,136,54)
};

static Mat fineTexture(const Mat& p) {
    Mat y;
    gray(p).convertTo(y,CV_32F);
    return Mat(blurAt(y,.52)-blurAt(y,1.22));
}

Mat restoreLocalTexture(const Mat& fused, const Mat& draft, const std::vector<Mat>& references) {
    if (fused.type()!=CV_8UC3 || fused.size()!=Size(512,512) ||
        draft.type()!=fused.type() || draft.size()!=fused.size())
        throw std::invalid_argument("Invalid texture source.");
    std::array<double,3> target{};
    for (const auto& p : references) {
        if (p.type()!=fused.type() || p.size()!=fused.size())
            throw std::invalid_argument("Invalid texture reference.");
        const Mat texture=fineTexture(p);
        for (size_t i=0;i<target.size();++i)
            target[i]=std::max(target[i],.93*norm(texture(textureRegions[i]),NORM_L2));
    }
    const Mat current=fineTexture(fused);
    Mat z;
    gray(draft).convertTo(z,CV_32F);
    const Mat fine=z-blurAt(z,1.2);
    const Mat response=blurAt(fine,.52)-blurAt(fine,1.22);
    Mat weight=Mat::zeros(z.size(),CV_32F);
    for (size_t i=0;i<target.size();++i) {
        const auto& r=textureRegions[i];
        const Mat u=current(r),v=response(r);
        const double deficit=target[i]*target[i]-u.dot(u);
        if (deficit<=0.) continue;
        // Solve ||u + a*v||^2 = target^2 separately for each missing band.
        // Reject unreliable gains later, after quantization and feathering.
        const double power=v.dot(v), cross=u.dot(v);
        if (power<=1.) continue;
        const double gain=std::min(1.05,(std::sqrt(cross*cross+deficit*power)-cross)/power);
        weight(Rect(r.x-8,r.y-8,r.width+16,r.height+16)).setTo(gain);
    }
    Mat f;
    fused.convertTo(f,CV_32F);
    const Mat delta=blurAt(weight,4.).mul(fine);
    return bytes(f+rgbPlane(cv::max(-32.,cv::min(32.,delta))));
}

bool retainsFeatureTexture(const Mat& trial, const Mat& reference) {
    if (trial.type()!=CV_8UC3 || trial.size()!=Size(512,512) ||
        trial.size()!=reference.size() || trial.type()!=reference.type())
        throw std::invalid_argument("Expected two aligned portraits.");
    const Mat a=fineTexture(trial), b=fineTexture(reference);
    // Compare fine texture independently in the two eye boxes and the lips.
    // A sharp rim, brow or strongly contrasted cheek cannot compensate for
    // the loss of detail in a different region.
    for (const Rect& r : textureRegions) {
        if (norm(a(r),NORM_L2)<.84*norm(b(r),NORM_L2)) return false;
    }
    return true;
}

std::vector<SharpView> resolveTexture(const Mat& raw, const std::vector<SharpView>& controls,
                                      const std::vector<Mat>& fused, const std::vector<Mat>& drafts, bool adaptive) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || fused.size()!=drafts.size() ||
        (fused.size()!=3 && fused.size()!=5) || controls.size()>drafts.size())
        throw std::invalid_argument("Invalid portrait texture inputs.");
    for (size_t i=0;i<drafts.size();++i)
        for (const Mat& p : {fused[i],drafts[i]})
            if (p.type()!=raw.type() || p.size()!=raw.size()) throw std::invalid_argument("Bad texture draft.");
    Mat eye;
    gray(raw(Rect(145,217,220,48))).convertTo(eye,CV_32F);
    // A clipped observation cannot supply valid colors or local contrast.
    if (!controls.empty() && quantile(eye,.03)<12.) return controls;
    std::vector<SharpView> pool=controls;
    std::vector<Mat> references;
    for (const auto& c : controls) references.push_back(c.image);
    for (size_t i=0;i<drafts.size();++i) {
        SharpView view;
        if (adaptive) {
            view.image=restoreLocalTexture(fused[i],drafts[i],references);
        } else {
            Mat f,z;
            fused[i].convertTo(f,CV_32F);
            gray(drafts[i]).convertTo(z,CV_32F);
            // Reintroduce only the finest generator frequencies. The phase
            // retains the boundary position and medium-scale contrast.
            const Mat fine=z-blurAt(z,1.32);
            const Mat y=gray(f);
            const Mat base=y-blurAt(y,1.32);
            const Mat delta=cv::max(-34.,cv::min(34.,.93*fine-.72*base));
            view.image=bytes(f+rgbPlane(delta));
        }
        view.hypothesis=5+int(i);
        if (!assessStructure(raw,view) || view.detail<1.8) continue;
        bool adequate=true;
        for (const auto& c : controls) {
            if (view.detail<.82*c.detail || !retainsFeatureTexture(view.image,c.image)) {
                adequate=false;
                break;
            }
        }
        if (adequate) pool.push_back(view);
    }
    auto selected=selectConditioned(pool);
    if (selected.size()>8) selected.resize(8);
    return selected;
}


// Split the spatial conditions along the measured eye-to-mouth axis in
// encoder coordinates. Each state is decoded as a whole face.
Mat expressionWeights(const FacePoints& p, int side) {
    if (!reliableExpressionPose(p,p) || side<8 || side>512 || (side&(side-1)))
        throw std::invalid_argument("Invalid spatial expression partition.");
    const Point2d eyes=(centre(p,60,8)+centre(p,68,8))*.5;
    const Point2d mouth=centre(p,76,12);
    const Point2d d=mouth-eyes;
    Mat mask(side,side,CV_32F);
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto offset=Point2d((x+.5)*512./side-.5,(y+.5)*512./side-.5)-eyes;
        const double t=std::clamp((offset.dot(d)/d.dot(d)-.30)/.40,0.,1.);
        mask.at<float>(y,x)=float(t*t*(3.-2.*t));
    }
    return mask;
}

std::vector<SharpView> projectMotion(const Mat& raw, const std::vector<SharpView>& initial,
                                      const std::vector<Mat>& phases, const std::vector<Mat>& drafts) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || phases.size()!=drafts.size() || phases.size()>8)
        throw std::invalid_argument("Mismatched motion drafts.");
    std::vector<SharpView> results;
    auto append=[&](const SharpView& v) {
        for (const auto& prev : results) {
            if (!differentShutterViews(prev.image,v.image)) return;
            const auto gap=localAppearanceResiduals(prev.image,v.image);
            if (std::count_if(gap.begin(),gap.end(),[](double x){return x>=.18;})<2) return;
        }
        results.push_back(v);
    };
    for (int i=0;i<int(phases.size());++i) {
        SharpView v{projectAppearance(phases[i],drafts[i])};
        if (!assessStructure(raw,v) || v.detail<1.8) continue;
        v.hypothesis=40+i;
        append(v);
    }
    for (const auto& v : initial) append(v);
    return results;
}

std::vector<SharpView> SharpGenerator::renderMotion(const Mat& raw, const PhaseTrace& local,
                                                      const std::vector<SharpView>& motion,
                                                      ov::InferRequest& geometry, std::vector<Mat>* audit, bool project) {
    if (raw.size()!=Size(512,512) || raw.type()!=CV_8UC3 || motion.size()>8)
        throw std::invalid_argument("Invalid motion render input.");
    bool glare=false;
    diffusePortrait(raw,&glare);
    Mat y;
    gray(raw(Rect(145,217,220,48))).convertTo(y,CV_32F);
    const bool relight=glare || quantile(y,.03)<12.;
    if (audit) {
        audit->clear();
        for (const auto& v : motion) audit->push_back(v.image);
    }
    std::vector<SharpView> result;
    auto add=[&](const Mat& image,int id) {
        SharpView v{image};
        if (!assessStructure(raw,v) || v.detail<1.6) return;
        for (const auto& prior : result) {
            if (!differentShutterViews(v.image,prior.image)) return;
            const auto gap=localAppearanceResiduals(v.image,prior.image);
            if (std::count_if(gap.begin(),gap.end(),[](double x){return x>=.18;})<2) return;
        }
        v.hypothesis=id;
        result.push_back(v);
    };
    std::vector<Mat> drafts;
    if (!relight) {
        for (const auto& v : motion) {
            const Mat draft=decode(encode(conditionedGuide(raw,v.image,false)));
            const Mat rendered=phaseTexture(v.image,draft);
            if (audit) {audit->push_back(draft);audit->push_back(rendered);}
            add(rendered,static_cast<int>(drafts.size()));
            drafts.push_back(draft);
        }
        // A fully generated alternative is useful only if it contributes
        // an appearance that none of the motion-guided images already cover.
        for (int i=0;i<int(drafts.size());++i)
            add(anchorExposure(raw,drafts[i],7.),8+i);
    }
    const bool retry=result.empty();
    if (retry) {
        result=sampleExpressions(raw,local,geometry,nullptr,true);
        for (auto& v : result) v.hypothesis+=16;
    }
    if (project && !drafts.empty()) {
        std::vector<Mat> phases;
        for (const auto& v : motion) phases.push_back(v.image);
        result=projectMotion(raw,result,phases,drafts);
    }
    std::cout << "rendered=" << drafts.size() << " retry=" << retry << " relight=" << relight << '\n';
    return result;
}

Mat sampleBorder(const Mat& draft, const Mat& source) {
    if (draft.size()!=Size(512,512) || draft.type()!=CV_8UC3 ||
        source.size()!=draft.size() || source.type()!=draft.type())
        throw std::invalid_argument("Invalid portrait border inputs.");
    Mat result=draft.clone();
    // Inverse projection at 1.12x loses up to 30 pixels at the top.
    // Discard all reflected pixels, including cubic interpolation support.
    for (int y=0;y<512;++y) for (int x=0;x<512;++x) {
        const int d=std::min({x,y,511-x,511-y});
        if (d>=56) continue;
        const double t=std::clamp((d-32.)/24.,0.,1.);
        const double w=t*t*(3.-2.*t);
        auto& dst=result.at<Vec3b>(y,x);
        auto src=source.at<Vec3b>(y,x);
        for (int c=0;c<3;++c) dst[c]=saturate_cast<uchar>(w*dst[c]+(1.-w)*src[c]);
    }
    return result;
}

std::vector<SharpView> completeSamples(const Mat& raw, const PhaseTrace& trace,
                                       const std::vector<Mat>& drafts, const std::vector<SharpView>& initial,
                                       bool pose) {
    if (drafts.size()!=2 && drafts.size()!=4)
        throw std::invalid_argument("Expected two or four expression drafts.");
    bool glare=false;
    const Mat diffuse=diffusePortrait(raw,&glare);
    Mat y;
    gray(raw(Rect(145,217,220,48))).convertTo(y,CV_32F);
    const bool shadow=quantile(y,.03)<12.;
    Mat source=shadow ? expressionGuide(diffuse,1) : diffuse;
    std::vector<SharpView> out;
    auto append=[&](SharpView v) {
        if (pose) v.image=sampleBorder(v.image,source);
        if (!assessStructure(raw,v) || v.detail<1.6) return;
        for (const auto& other : out) {
            if (!differentShutterViews(v.image,other.image)) return;
            const auto gap=localAppearanceResiduals(v.image,other.image);
            if (std::count_if(gap.begin(),gap.end(),[](double x){return x>=.18;})<2) return;
        }
        out.push_back(v);
    };
    for (auto v : initial) append(v);
    if (glare || shadow) return out;

    // The direction of motion does not prescribe an expression.
    // Search the remaining temporal assignments without decoding again.
    std::vector<SharpView> extras;
    constexpr int slots[]={1,2,0,3};
    for (int i=0;i<int(drafts.size());++i) {
        const Mat& draft=drafts[i];
        SharpView prior;
        for (double radius : {7.,4.5,3.2}) {
            SharpView v{anchorExposure(diffuse,draft,radius)};
            if (assessStructure(raw,v) && v.detail>=1.6) { prior=v; break; }
        }
        for (int j=0;j<4;++j) {
            if (slots[i]==j) continue;
            const auto fused=fusePhaseDetail(trace.views[j].image,draft);
            SharpView v{restoreLocalTexture(fused,draft,{prior.image.empty() ? draft:prior.image})};
            if (!assessStructure(raw,v) || v.detail<std::max(1.8,.82*prior.detail)) continue;
            if (!prior.image.empty() && !retainsFeatureTexture(v.image,prior.image)) continue;
            v.hypothesis=8+4*i+j;
            extras.push_back(v);
        }
    }
    std::stable_sort(extras.begin(),extras.end(),[](const auto& a,const auto& b){
        return a.replay+.025*std::min(4.,a.detail)>b.replay+.025*std::min(4.,b.detail);
    });
    for (const auto& v : extras) append(v);
    return out;
}

std::vector<SharpView> SharpGenerator::sampleExpressions(const Mat& raw, const PhaseTrace& trace,
                                                          ov::InferRequest& geometry, std::vector<Mat>* audit, bool explore) {
    if (audit) audit->clear();
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512))
        throw std::invalid_argument("Expected one aligned 512px portrait.");
    FacePoints points{};
    const bool pose=expressionPose(raw,geometry,points);
    bool glare=false;
    const Mat diffuse=diffusePortrait(raw,&glare);
    Mat y;
    gray(raw(Rect(145,217,220,48))).convertTo(y,CV_32F);
    const bool shadow=quantile(y,.03)<12.;
    const Mat source=glare && pose ? softOrbitGuide(diffuse,points) : diffuse;
    // Recenter the face for a second alignment interpretation. Use the
    // same mapping on the two feature pyramids, undo it before all checks.
    const double scale=pose ? 1.12 : 1.;
    const Matx23d map(-scale,0.,255.5*(1.+scale),0.,scale,277.*(1.-scale));
    FacePoints projected=points;
    if (pose) for (auto& q : projected)
        q={map(0,0)*q.x+map(0,2),map(1,1)*q.y+map(1,2)};
    // Swap eye groups and reverse each contour for mirrored coordinates.
    if (pose) {
        const auto mirrored=projected;
        for (int k=0;k<8;++k) {
            projected[60+k]=mirrored[68+(12-k)%8];
            projected[68+k]=mirrored[60+(12-k)%8];
        }
        for (int k=0;k<12;++k) projected[76+k]=mirrored[76+(18-k)%12];
    }
    const bool split=pose && reliableExpressionPose(projected,projected);
    if (audit) for (const auto& v : trace.views) audit->push_back(v.image);
    std::array<Features,2> states;
    for (int i=0;i<2;++i) {
        Mat guide;
        if (pose) {
            guide=guidedExpression(source,i+1,&points);
            if (!glare && !shadow) {
                const Mat motion=conditionedGuide(raw,trace.views[i ? 2:1].image,false);
                addWeighted(guide,.67,motion,.33,0.,guide);
            }
        } else {
            guide=conditionedGuide(diffuse,trace.views[i ? 2:1].image,i!=0);
        }
        Mat aligned;
        warpAffine(guide,aligned,map,raw.size(),INTER_CUBIC,BORDER_REFLECT_101);
        if (audit) audit->push_back(aligned);
        states[i]=encode(aligned);
    }
    std::vector<SharpView> pool;
    std::vector<Mat> drafts;
    const int count=split ? 4:2;
    std::cout << "spatial=" << count << " pose=" << pose << " glare=" << glare << " shadow=" << shadow << '\n';
    for (int i=0;i<count;++i) {
        const auto& upper=states[i%2];
        const auto& lower=states[1-i%2];
        Features layers=upper;
        if (i>=2) {
            // Preserve one global style. Mix only spatial scale/shift
            // tensors; the two cross combinations reverse the assignment.
            for (size_t k=1;k<layers.size();++k) {
                const auto dims=upper[k].get_shape();
                const int side=static_cast<int>(dims[2]);
                const Mat mask=expressionWeights(projected,side);
                const auto* a=upper[k].data<const float>();
                const auto* b=lower[k].data<const float>();
                layers[k]=ov::Tensor(ov::element::f32,dims);
                auto* dst=layers[k].data<float>();
                for (size_t c=0;c<dims[1];++c) {
                    const size_t base=c*side*side;
                    for (int n=0;n<side*side;++n) {
                        const auto j=base+n;
                        dst[j]=a[j]+mask.ptr<float>()[n]*(b[j]-a[j]);
                    }
                }
            }
        }
        Mat draft;
        warpAffine(decode(layers),draft,map,raw.size(),INTER_CUBIC|WARP_INVERSE_MAP,BORDER_REFLECT_101);
        if (explore) drafts.push_back(draft);
        if (audit) audit->push_back(draft);
        SharpView prior;
        for (double radius : {0.,7.,4.5,3.2}) {
            if (radius==0. && !shadow) continue;
            SharpView v{radius==0. ? draft : anchorExposure(diffuse,draft,radius)};
            if (!assessStructure(raw,v) || v.detail<1.6) continue;
            v.hypothesis=i;
            prior=v;
            pool.push_back(v);
            break;
        }
        // The original exposure may contain clipped black pixels or a
        // reflection; never put those pixels back into a relit estimate.
        if (!shadow && !glare) {
            constexpr int slots[]={1,2,0,3};
            const Mat fused=fusePhaseDetail(trace.views[slots[i]].image,draft);
            SharpView v{restoreLocalTexture(fused,draft,{prior.image.empty() ? draft:prior.image})};
            if (audit) audit->push_back(v.image);
            if (assessStructure(raw,v) && v.detail>=std::max(1.8,.82*prior.detail) &&
                (prior.image.empty() || retainsFeatureTexture(v.image,prior.image))) {
                v.hypothesis=i+4;
                pool.push_back(v);
            }
        }
    }
    if (explore) return completeSamples(raw,trace,drafts,selectConditioned(pool),pose);
    return selectConditioned(pool);
}

void SharpGenerator::appendAnchored(const Mat& raw, ov::InferRequest& geometry,
                                     std::vector<SharpView>& views, std::vector<Mat>* audit) {
    if (raw.type()!=CV_8UC3 || raw.size()!=Size(512,512) || views.size()>8)
        throw std::invalid_argument("Expected one aligned face and up to eight views.");
    if (audit) audit->clear();
    FacePoints p{};
    const bool pose=expressionPose(raw,geometry,p);
    // If the observed pose is unreliable, never impose frontal eyes or lips.
    const int count=pose ? 3 : 1;
    std::array<SharpView,3> trial{};
    const auto initial=views.size();
    Mat y;
    gray(raw).convertTo(y,CV_32F);
    const bool shadow=quantile(y(Rect(145,217,220,48)),.03)<12.;
    for (int id=0;id<count;++id) {
        Mat guide=guidedExpression(raw,id,pose ? &p : nullptr);
        Mat draft=decode(encode(guide));
        if (audit) {
            audit->push_back(guide);
            audit->push_back(draft);
        }
        // Evaluate exactly the pixels that will be returned. In deep shadow,
        // test a relit image before reintroducing the clipped shadows.
        for (double scale : {0.,7.,4.5,3.2}) {
            if (scale==0. && !shadow) continue;
            SharpView v{scale==0. ? draft : anchorExposure(raw,draft,scale)};
            if (!assessStructure(raw,v) || v.detail<1.6) continue;
            v.hypothesis=24+id;
            trial[id]=v;
            break;
        }
    }
    for (int id : (shadow ? std::array{1,2,0} : std::array{0,1,2})) {
        const auto& v=trial[id];
        if (v.image.empty() || views.size()>=8) continue;
        if (std::ranges::all_of(views,[&](const auto& other){return differentShutterViews(other.image,v.image);}))
            views.push_back(v);
    }
    std::cout << "pose=" << pose << " shadow=" << shadow << " prior=" << initial
              << " augmented=" << views.size() << " eligible=";
    for (int i=0;i<count;++i) std::cout << !trial[i].image.empty();
    std::cout << '\n';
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
