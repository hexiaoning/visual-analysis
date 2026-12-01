#include "portrait.h"
#include "block_portrait.h"
#include "model_session.h"
#include "vision_models.h"
#include "../tools/portrait_screen/screen_restore.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include <opencv2/calib3d.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace visual {
namespace {

constexpr int detectorSize = 640;
constexpr int portraitSize = 512;
constexpr float detectionThreshold = .4f;
constexpr float overlapThreshold = .4f;
const std::array<cv::Point2f, 5> ffhq{{
    {192.98138f, 239.94708f}, {318.90277f, 240.1936f}, {256.63416f, 314.01935f},
    {201.26117f, 371.41043f}, {313.08905f, 371.15118f},
}};

using Inference = ModelSession;

struct Detection {
    cv::Rect2f box;
    std::array<cv::Point2f, 5> landmarks;
    float score;
    double centeredMerit;
};

float intersectionOverUnion(const cv::Rect2f& first, const cv::Rect2f& second) {
    const float width = std::min(first.br().x, second.br().x) - std::max(first.x, second.x) + 1;
    const float height = std::min(first.br().y, second.br().y) - std::max(first.y, second.y) + 1;
    const float overlap = std::max(width, 0.f) * std::max(height, 0.f);
    const float total = (first.width + 1) * (first.height + 1)
                      + (second.width + 1) * (second.height + 1) - overlap;
    return overlap / std::max(total, 1e-9f);
}

std::vector<Detection> detect(Inference& detector, const cv::Mat& image, float threshold,
                              bool keepAnchors = false) {
    const double ratio = std::min(double(detectorSize) / image.cols, double(detectorSize) / image.rows);
    const int width = std::max(1, cvRound(image.cols * ratio));
    const int height = std::max(1, cvRound(image.rows * ratio));
    cv::Mat canvas = cv::Mat::zeros(detectorSize, detectorSize, CV_8UC3);
    cv::resize(image, canvas(cv::Rect(0, 0, width, height)), {width, height});
    const auto outputs = detector.run(cv::dnn::blobFromImage(canvas, 1. / 128, {}, {127.5, 127.5, 127.5}, true));
    if (outputs.size() != 9) {
        throw std::runtime_error("SCRFD did not return nine output tensors.");
    }
    const auto clampX = [&](float x) { return float(std::clamp(x / ratio, 0., image.cols - 1.)); };
    const auto clampY = [&](float y) { return float(std::clamp(y / ratio, 0., image.rows - 1.)); };
    std::vector<Detection> detections;
    for (int level = 0; level < 3; ++level) {
        const int stride = 8 << level;
        const size_t grid = detectorSize / stride;
        const auto& scores = outputs[level];
        const auto& boxes = outputs[level + 3];
        const auto& points = outputs[level + 6];
        const size_t count = grid * grid * 2;
        if (scores.GetTensorTypeAndShapeInfo().GetElementCount() != count ||
            boxes.GetTensorTypeAndShapeInfo().GetElementCount() != count * 4 ||
            points.GetTensorTypeAndShapeInfo().GetElementCount() != count * 10) {
            throw std::runtime_error("SCRFD output does not match the 640-pixel anchor grid.");
        }
        for (size_t index = 0; index < count; ++index) {
            const float score = scores.GetTensorData<float>()[index];
            if (score < threshold) {
                continue;
            }
            const float x = float(index / 2 % grid * stride);
            const float y = float(index / 2 / grid * stride);
            const auto* box = boxes.GetTensorData<float>() + index * 4;
            const auto* point = points.GetTensorData<float>() + index * 10;
            const double relative = std::hypot(x / ratio / image.cols - .5, y / ratio / image.rows - .5);
            const float extent = box[0] + box[1] + box[2] + box[3];
            Detection found{
                cv::Rect2f(cv::Point2f(clampX(x - box[0] * stride), clampY(y - box[1] * stride)),
                           cv::Point2f(clampX(x + box[2] * stride), clampY(y + box[3] * stride))),
                {}, score, score - 1.1 * relative + .002 * std::min(extent, 20.f)
            };
            for (size_t landmark = 0; landmark < found.landmarks.size(); ++landmark) {
                found.landmarks[landmark] = {
                    float((x + point[2 * landmark] * stride) / ratio),
                    float((y + point[2 * landmark + 1] * stride) / ratio),
                };
            }
            detections.push_back(found);
        }
    }
    if (keepAnchors)
        return detections;
    std::stable_sort(detections.begin(), detections.end(),
                     [](const auto& a, const auto& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    for (const auto& candidate : detections) {
        if (std::none_of(kept.begin(), kept.end(), [&](const auto& existing) {
                return intersectionOverUnion(candidate.box, existing.box) > overlapThreshold;
            })) {
            kept.push_back(candidate);
            if (kept.size() == 100) {
                break;
            }
        }
    }
    return kept;
}

struct Face {
    cv::Mat crop;
    cv::Mat transform;
    float detectionScore;
    cv::Rect2f bounds;
};

std::vector<Face> align(Inference& detector, const cv::Mat& pixels, std::optional<cv::Rect> region,
                       float threshold) {
    std::vector<Face> faces;
    const std::vector<cv::Point2f> destination(ffhq.begin(), ffhq.end());
    for (const auto& detection : detect(detector, pixels, threshold)) {
        const auto center = (detection.box.tl() + detection.box.br()) * .5f;
        if (region && !region->contains(cv::Point(cvRound(center.x), cvRound(center.y)))) {
            continue;
        }
        if (std::min(detection.box.width, detection.box.height) < 24 ||
            cv::norm(detection.landmarks[0] - detection.landmarks[1]) < 6) {
            continue;
        }
        const std::vector<cv::Point2f> source(detection.landmarks.begin(), detection.landmarks.end());
        auto matrix = cv::estimateAffinePartial2D(source, destination, cv::noArray(), cv::LMEDS);
        if (matrix.empty() || !cv::checkRange(matrix)) {
            continue;
        }
        matrix.convertTo(matrix, CV_32F);
        std::vector<cv::Point2f> aligned;
        cv::transform(source, aligned, matrix);
        bool reliable = true;
        for (size_t index = 0; index < aligned.size(); ++index) {
            reliable &= cv::norm(aligned[index] - ffhq[index]) <= portraitSize * .14;
        }
        if (!reliable) {
            continue;
        }
        cv::Mat crop;
        cv::warpAffine(pixels, crop, matrix, {portraitSize, portraitSize},
                       cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        faces.push_back({std::move(crop), std::move(matrix), detection.score, detection.box});
    }
    return faces;
}

std::vector<Face> findFaces(Inference& detector, const cv::Mat& image, std::optional<cv::Rect> region,
                           bool preferRecall = false) {
    auto faces = align(detector, image, region, detectionThreshold);
    if (!faces.empty()) {
        return faces;
    }
    cv::Mat reducedPattern;
    cv::GaussianBlur(image, reducedPattern, {}, .9);
    faces = align(detector, reducedPattern, region, detectionThreshold);
    if (faces.empty() && preferRecall) {
        faces = align(detector, reducedPattern, region, .32f);
    }
    return faces;
}

cv::Mat inferPortrait(Inference& model, const cv::Mat& crop) {
    const auto output = model.run(cv::dnn::blobFromImage(crop, 1. / 127.5, {}, {127.5, 127.5, 127.5}, true));
    const auto shape = output.at(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape != std::vector<int64_t>{1, 3, portraitSize, portraitSize}) {
        throw std::runtime_error("Invalid portrait output tensor dimensions.");
    }
    const float* values = output[0].GetTensorData<float>();
    cv::Mat result(portraitSize, portraitSize, CV_8UC3);
    constexpr size_t plane = portraitSize * portraitSize;
    for (size_t index = 0; index < plane; ++index) {
        auto& pixel = result.ptr<cv::Vec3b>()[index];
        for (size_t channel = 0; channel < 3; ++channel) {
            const auto sample = values[index + (2 - channel) * plane];
            if (!std::isfinite(sample)) {
                throw std::runtime_error("Nonfinite portrait model output.");
            }
            pixel[static_cast<int>(channel)] = cv::saturate_cast<uchar>((sample + 1) * 127.5f);
        }
    }
    return result;
}

cv::Mat gray(const cv::Mat& bgr) {
    cv::Mat result;
    cv::cvtColor(bgr, result, cv::COLOR_BGR2GRAY);
    result.convertTo(result, CV_32F, 1. / 255);
    return result;
}

cv::Mat edgeMagnitude(const cv::Mat& image) {
    cv::Mat x, y, result;
    cv::Sobel(image, x, CV_32F, 1, 0);
    cv::Sobel(image, y, CV_32F, 0, 1);
    cv::magnitude(x, y, result);
    return result;
}

double roundScore(double value) {
    return std::round(value * 100) / 100;
}

}

Candidate scoreRestoration(const std::string& model, const cv::Mat& candidate, const cv::Mat& source) {
    auto before = gray(source);
    auto after = gray(candidate);
    cv::Mat beforeBlurred, afterBlurred, difference, smoothed;
    cv::GaussianBlur(before, beforeBlurred, {}, 1.15);
    cv::GaussianBlur(after, afterBlurred, {}, 1.15);
    cv::absdiff(beforeBlurred, afterBlurred, difference);
    const double agreement = std::clamp(1 - 3 * cv::mean(difference)[0], 0., 1.);
    cv::GaussianBlur(before, smoothed, {3, 3}, .6);
    const auto beforeEdges = edgeMagnitude(smoothed);
    const auto afterEdges = edgeMagnitude(after);
    const auto* first = beforeEdges.ptr<float>();
    std::vector<float> values(first, first + beforeEdges.total());
    const auto threshold = values.begin() + values.size() * 7 / 10;
    std::nth_element(values.begin(), threshold, values.end());
    const cv::Mat support = beforeEdges > std::max(.08f, *threshold);
    const double detail = std::clamp((cv::mean(afterEdges, support)[0] /
        std::max(cv::mean(beforeEdges, support)[0], .01) - 1) / 1.2, 0., 1.);
    return {model, {}, roundScore(80 * agreement + 20 * detail),
        roundScore(100 * agreement), roundScore(100 * detail), false};
}

void rankRestorations(Candidates& candidates) {
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        if (a.score == b.score) {
            return a.agreement == b.agreement ? a.model < b.model : a.agreement > b.agreement;
        }
        return a.score > b.score;
    });
}

namespace {

void composite(cv::Mat& original, const Face& face, const cv::Mat& prediction) {
    static const cv::Mat alpha = [] {
        cv::Mat mask(portraitSize, portraitSize, CV_32F);
        for (int row = 0; row < mask.rows; ++row) {
            for (int col = 0; col < mask.cols; ++col) {
                const double x = (2. * col / (mask.cols - 1) - 1) / .83;
                const double y = (2. * row / (mask.rows - 1) - 1.10) / .89;
                mask.at<float>(row, col) = float(std::clamp((1 - x*x - y*y) * 3, 0., 1.));
            }
        }
        return mask;
    }();
    cv::Mat inverse;
    cv::invertAffineTransform(face.transform, inverse);
    const std::vector<cv::Point2f> corners{
        {0, 0}, {portraitSize, 0}, {portraitSize, portraitSize}, {0, portraitSize}
    };
    std::vector<cv::Point2f> limits;
    cv::transform(corners, limits, inverse);
    const auto bounds = cv::boundingRect(limits) & cv::Rect(0, 0, original.cols, original.rows);
    if (bounds.empty()) {
        return;
    }
    inverse.at<float>(0, 2) -= bounds.x;
    inverse.at<float>(1, 2) -= bounds.y;
    cv::Mat weights, pixels;
    cv::warpAffine(alpha, weights, inverse, bounds.size());
    cv::warpAffine(prediction, pixels, inverse, bounds.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    auto destination = original(bounds);
    for (int row = 0; row < bounds.height; ++row) {
        for (int col = 0; col < bounds.width; ++col) {
            const float weight = weights.at<float>(row, col);
            auto& dst = destination.at<cv::Vec3b>(row, col);
            const auto src = pixels.at<cv::Vec3b>(row, col);
            for (int channel = 0; channel < 3; ++channel) {
                dst[channel] = cv::saturate_cast<uchar>(dst[channel] * (1 - weight) + src[channel] * weight);
            }
        }
    }
}

cv::Mat restoreInput(const cv::Mat& original) {
    cv::Mat prepared;
    cv::GaussianBlur(original, prepared, {}, 1.35);
    cv::addWeighted(prepared, .72, original, .28, 0, prepared);
    if (cv::mean(gray(prepared)(cv::Rect(160, 220, 192, 176)))[0] < .32) {
        // Slightly open shadows during inference. The source comparison still uses the original crop.
        prepared.convertTo(prepared, -1, 1.06, 7);
    }
    return prepared;
}

cv::Mat emphasizeSourceEdges(const cv::Mat& restored, const cv::Mat& original) {
    cv::Mat sourceSmoothed, sourceEdges, confidence;
    cv::GaussianBlur(gray(original), sourceSmoothed, {}, 2.0);
    cv::min(edgeMagnitude(sourceSmoothed) * 3.0, 1.0, confidence);
    cv::Mat yuv;
    cv::cvtColor(restored, yuv, cv::COLOR_BGR2YCrCb);
    std::vector<cv::Mat> channels;
    cv::split(yuv, channels);
    cv::Mat y, smooth, residual;
    channels[0].convertTo(y, CV_32F);
    cv::GaussianBlur(y, smooth, {}, 1.65);
    cv::max((y - smooth) * .65, -9.0, residual);
    cv::min(residual, 9.0, residual);
    cv::Mat emphasized = y + residual.mul(confidence);
    emphasized.convertTo(channels[0], CV_8U);
    cv::merge(channels, yuv);
    cv::Mat output;
    cv::cvtColor(yuv, output, cv::COLOR_YCrCb2BGR);
    return output;
}

struct PortraitOption {
    Candidate preview;
    std::vector<cv::Mat> structure;
    double fragmentedDetail{};
};

double fragmentedDetail(const cv::Mat& reduced) {
    const auto core = gray(reduced)(cv::Rect(48, 70, 96, 100));
    cv::Mat smoothed, dx, dy, laplacian, xx, xy, yy;
    cv::GaussianBlur(core, smoothed, {}, 1.6);
    cv::Sobel(smoothed, dx, CV_32F, 1, 0, 3, .125);
    cv::Sobel(smoothed, dy, CV_32F, 0, 1, 3, .125);
    cv::Laplacian(core, laplacian, CV_32F);
    cv::GaussianBlur(dx.mul(dx), xx, {}, 2);
    cv::GaussianBlur(dx.mul(dy), xy, {}, 2);
    cv::GaussianBlur(dy.mul(dy), yy, {}, 2);
    cv::Mat magnitude, coherence;
    cv::magnitude(xx - yy, xy * 2, magnitude);
    cv::divide(magnitude, xx + yy + .000001, coherence);
    // Isolated high-frequency fragments should not count as useful detail.
    cv::Mat absoluteLaplacian = cv::abs(laplacian);
    return cv::mean(absoluteLaplacian.mul(1 - coherence))[0];
}

cv::Mat facialStructure(const cv::Mat& pixels) {
    cv::Mat reduced, largeScale;
    cv::resize(gray(pixels), reduced, {128, 128}, 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(reduced, largeScale, {}, 2.0);
    return reduced - largeScale;
}

bool meaningfullyDifferent(const cv::Mat& first, const cv::Mat& second) {
    cv::Mat difference;
    cv::absdiff(first, second, difference);
    const std::array<cv::Rect, 3> regions{
        cv::Rect(41, 54, 18, 13), cv::Rect(70, 54, 18, 13), cv::Rect(46, 86, 36, 16),
    };
    return std::any_of(regions.begin(), regions.end(), [&](const auto& region) {
        const auto patch = difference(region);
        return cv::countNonZero(patch > .038) > patch.total() * .20;
    });
}

bool meaningfullyDifferent(const PortraitOption& first, const PortraitOption& second) {
    for (size_t index = 0; index < first.structure.size(); ++index) {
        if (meaningfullyDifferent(first.structure[index], second.structure[index])) {
            return true;
        }
    }
    return false;
}

PortraitOption produceOption(Inference& model, std::string label, const cv::Mat& original,
                             const std::vector<Face>& faces, bool prepared) {
    PortraitOption option{{label, original.clone(), 101}, {}};
    for (const auto& face : faces) {
        const auto input = prepared ? restoreInput(face.crop) : face.crop;
        const auto restored = emphasizeSourceEdges(inferPortrait(model, input), face.crop);
        auto scored = scoreRestoration(label, restored, face.crop);
        cv::Mat reducedSource, reducedCandidate;
        cv::resize(face.crop, reducedSource, {192, 192}, 0, 0, cv::INTER_AREA);
        cv::resize(restored, reducedCandidate, {192, 192}, 0, 0, cv::INTER_AREA);
        scored.detail = scoreRestoration(label, reducedCandidate, reducedSource).detail;
        const auto fragmented = fragmentedDetail(reducedCandidate);
        scored.score = roundScore(std::max(0., scored.agreement * .86 + scored.detail * .14
                                               - std::min(350 * fragmented, 12.)));
        option.fragmentedDetail = std::max(option.fragmentedDetail, fragmented);
        if (scored.score < option.preview.score) {
            option.preview.score = scored.score;
            option.preview.agreement = scored.agreement;
            option.preview.detail = scored.detail;
        }
        option.structure.push_back(facialStructure(restored));
        composite(option.preview.pixels, face, restored);
    }
    return option;
}

}

std::vector<Candidates> restorePortraits(
    const std::vector<cv::Mat>& images, const std::filesystem::path& modelDirectory,
    std::optional<cv::Rect> region, bool preferRecall) {
    std::vector<std::vector<Face>> aligned;
    {
        Inference detector(modelDirectory / L"scrfd_10g_bnkps.onnx");
        for (const auto& image : images) {
            if (image.empty() || image.type() != CV_8UC3) {
                throw std::runtime_error("Portrait input must be a decoded 8-bit color image.");
            }
            aligned.push_back(findFaces(detector, image, region, preferRecall));
        }
    }
    std::vector<Candidates> candidates(images.size());
    std::vector<std::vector<PortraitOption>> options(images.size());
    constexpr std::array models{
        std::pair{L"pcflow-bfr-fp32.onnx", "PCFlow"},
        std::pair{L"gfpgan-v1.4-fp32.onnx", "GFPGAN v1.4"},
    };
    if (std::none_of(aligned.begin(), aligned.end(), [](const auto& faces) { return !faces.empty(); })) {
        return candidates;
    }
    std::string firstError;
    for (const auto& [file, model] : models) {
        try {
            Inference net(modelDirectory / file);
            for (size_t index = 0; index < images.size(); ++index) {
                if (aligned[index].empty()) {
                    continue;
                }
                options[index].push_back(produceOption(net, model, images[index], aligned[index], false));
                if (preferRecall) {
                    options[index].push_back(produceOption(net, std::string(model) + " · 去屏纹",
                                                           images[index], aligned[index], true));
                }
            }
        } catch (const std::exception& error) {
            if (firstError.empty()) {
                firstError = error.what();
            }
        }
    }
    if (std::none_of(options.begin(), options.end(), [](const auto& items) { return !items.empty(); })) {
        throw std::runtime_error(firstError);
    }
    for (size_t index = 0; index < candidates.size(); ++index) {
        auto& ranked = options[index];
        if (ranked.empty()) {
            continue;
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.preview.score > b.preview.score;
        });
        auto& best = ranked.front();
        const auto firstAlternative = ranked.begin() + 1;
        const auto alternative = std::find_if(firstAlternative, ranked.end(), [&](const auto& option) {
            return best.preview.agreement >= 92 && option.preview.agreement >= 92
                && best.preview.agreement - option.preview.agreement <= 3
                && option.fragmentedDetail <= std::max(best.fragmentedDetail * 1.45, best.fragmentedDetail + .003)
                && meaningfullyDifferent(best, option);
        });
        const bool modelAgreement = std::any_of(firstAlternative, ranked.end(), [&](const auto& option) {
            return option.preview.model.starts_with("GFPGAN") != best.preview.model.starts_with("GFPGAN")
                && option.preview.agreement >= 92 && !meaningfullyDifferent(best, option);
        });
        const bool reliableLandmarks = std::all_of(aligned[index].begin(), aligned[index].end(), [](const auto& face) {
            return face.detectionScore >= .65f;
        });
        best.preview.moderateConfidence = best.preview.agreement >= 94 && reliableLandmarks
                                         && modelAgreement && alternative == ranked.end();
        candidates[index].push_back(std::move(best.preview));
        if (alternative != ranked.end()) {
            candidates[index].push_back(std::move(alternative->preview));
        }
    }
    return candidates;
}

std::optional<cv::Matx23d> largestPortraitAlignment(const cv::Mat& source,
                                                       const std::filesystem::path& models, bool preferGpu) {
    if (source.empty() || source.type() != CV_8UC3)
        throw std::invalid_argument("Portrait alignment requires an 8-bit color image");
    Inference detector(models / L"scrfd_10g_bnkps.onnx", preferGpu);
    const auto faces = findFaces(detector, source, std::nullopt, true);
    if (faces.empty())
        return std::nullopt;
    const auto largest = std::max_element(faces.begin(), faces.end(),
        [](const auto& a, const auto& b) { return a.bounds.area() < b.bounds.area(); });
    cv::Matx23d matrix;
    largest->transform.convertTo(matrix, CV_64F);
    return matrix;
}

namespace {

struct CenteredPose {
    cv::Matx23d alignment;
    float score;
    double error;
};

std::optional<cv::Matx23d> centeredScreenFace(Inference& detector, const cv::Mat& image) {
    // Preserve the anchor coordinates used to fit the screen-portrait candidates.
    const std::vector<cv::Point2f> anchors{
        {192.98f, 239.95f}, {318.90f, 240.19f}, {256.63f, 314.02f},
        {201.26f, 371.41f}, {313.09f, 371.15f}
    };
    std::optional<CenteredPose> best;
    for (const double fraction : {0., .15, .30, .45}) {
        const int pad = cvRound(fraction * std::max(image.cols, image.rows));
        cv::Mat padded;
        cv::copyMakeBorder(image, padded, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar::all(128));
        double merit = -std::numeric_limits<double>::infinity();
        std::optional<CenteredPose> centered;
        for (const auto& face : detect(detector, padded, .25f, true)) {
            if (face.centeredMerit <= merit || cv::norm(face.landmarks[0] - face.landmarks[1]) < 6.)
                continue;
            const std::vector<cv::Point2f> marks(face.landmarks.begin(), face.landmarks.end());
            cv::Mat fitted = cv::estimateAffinePartial2D(marks, anchors, cv::noArray(), cv::LMEDS);
            if (fitted.empty() || !cv::checkRange(fitted))
                continue;
            std::vector<cv::Point2f> projected;
            cv::transform(marks, projected, fitted);
            double error = 0.;
            for (size_t i = 0; i < anchors.size(); ++i)
                error = std::max(error, cv::norm(projected[i] - anchors[i]));
            if (error > 62.)
                continue;
            cv::Matx23d m;
            fitted.convertTo(m, CV_64F);
            m(0, 2) += pad*(m(0, 0) + m(0, 1));
            m(1, 2) += pad*(m(1, 0) + m(1, 1));
            centered = CenteredPose{m, face.score, error};
            merit = face.centeredMerit;
        }
        if (!centered || centered->score < .48f ||
            std::hypot(centered->alignment(0, 0), centered->alignment(0, 1)) > 125.92/16.)
            continue;
        if (!best || std::pair{centered->score, -centered->error} > std::pair{best->score, -best->error})
            best = centered;
    }
    return best ? std::optional{best->alignment} : std::nullopt;
}

cv::Mat screenModelImage(Inference& model, const cv::Mat& input, bool portraitRange) {
    const double gain = portraitRange ? 1./127.5 : 1./255.;
    const auto mean = cv::Scalar::all(portraitRange ? 127.5 : 0.);
    const auto result = model.run(cv::dnn::blobFromImage(input, gain, input.size(), mean, true));
    const auto& tensor = result.at(0);
    const auto shape = tensor.GetTensorTypeAndShapeInfo();
    if (shape.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.GetShape() != std::vector<int64_t>{1, 3, 512, 512})
        throw std::runtime_error("Invalid screen portrait model output type or dimensions");
    const auto* values = tensor.GetTensorData<float>();
    constexpr size_t plane = 512 * 512;
    cv::Mat decoded(512, 512, CV_8UC3);
    auto* pixels = decoded.ptr<cv::Vec3b>();
    for (size_t i = 0; i < plane; ++i) {
        for (int channel = 0; channel < 3; ++channel) {
            const float sample = values[(2-channel)*plane+i];
            if (!std::isfinite(sample))
                throw std::runtime_error("Nonfinite screen portrait model output");
            pixels[i][channel] = portraitRange
                ? static_cast<uchar>(std::clamp((.5f*sample+.5f)*255.f+.5f, 0.f, 255.f))
                : cv::saturate_cast<uchar>(sample*255.f);
        }
    }
    return decoded;
}

cv::Mat screenModelImage(const std::filesystem::path& path, const cv::Mat& input, bool portraitRange,
                         bool preferGpu) {
    Inference model(path, preferGpu);
    return screenModelImage(model, input, portraitRange);
}

} // namespace

std::optional<cv::Matx23d> centeredScreenAlignment(const cv::Mat& image, const std::filesystem::path& models) {
    Inference detector(models / L"scrfd_10g_bnkps.onnx", false);
    return centeredScreenFace(detector, image);
}

PortraitVariants inferBlockPortraitAnchors(const cv::Mat& guide, const std::filesystem::path& models,
                                          bool includePcflow, bool preferGpu, const std::atomic<bool>& cancel) {
    PortraitVariants result;
    result.emplace_back("gfpgan", screenModelImage(models / L"gfpgan-v1.4-fp32.onnx", guide, true, preferGpu));
    if (cancel)
        throw std::runtime_error("Block portrait restoration canceled");
    if (includePcflow)
        result.emplace_back("pcflow", screenModelImage(models / L"pcflow-bfr-fp32.onnx", guide, true, preferGpu));
    return result;
}

std::vector<PortraitVariants> inferBlockPortraitAnchorSets(const std::vector<cv::Mat>& guides,
                                                           const std::filesystem::path& models, bool includePcflow,
                                                           bool preferGpu, const std::atomic<bool>& cancel) {
    std::vector<PortraitVariants> results(guides.size());
    const auto run = [&](const char* name, const wchar_t* modelFile) {
        if (cancel)
            throw std::runtime_error("Block portrait restoration canceled");
        Inference model(models / modelFile, preferGpu);
        for (size_t i = 0; i < guides.size(); ++i) {
            if (cancel)
                throw std::runtime_error("Block portrait restoration canceled");
            results[i].emplace_back(name, screenModelImage(model, guides[i], true));
        }
    };
    run("gfpgan", L"gfpgan-v1.4-fp32.onnx");
    if (includePcflow)
        run("pcflow", L"pcflow-bfr-fp32.onnx");
    return results;
}

std::optional<ScreenPortraitResult> restoreMoirePortrait(
    const cv::Mat& source, const cv::Matx23d& sourceToAligned,
    const std::filesystem::path& models, bool preferGpu, const std::atomic<bool>& cancel) {
    const double scale = 512. / std::max(source.cols, source.rows);
    const double x = 256. - .5*scale*source.cols, y = 256. - .5*scale*source.rows;
    const cv::Matx23d scene(scale, 0., x, 0., scale, y);
    cv::Mat view;
    cv::warpAffine(source, view, scene, {512, 512}, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    const auto corrected = screenModelImage(models / L"esdnet-tip-512.onnx", view, false, preferGpu);
    if (cancel)
        throw std::runtime_error("Screen portrait restoration canceled");
    const cv::Matx33d sceneToSource(1./scale, 0., -x/scale, 0., 1./scale, -y/scale, 0., 0., 1.);
    cv::Mat aligned;
    cv::warpAffine(corrected, aligned, sourceToAligned*sceneToSource, {512, 512},
                   cv::INTER_CUBIC, cv::BORDER_REFLECT_101);
    const auto secondFace = centeredScreenAlignment(aligned, models);
    if (cancel)
        throw std::runtime_error("Screen portrait restoration canceled");
    if (!secondFace)
        return std::nullopt;
    const auto& m = *secondFace;
    const auto stage = cv::getRotationMatrix2D_(cv::Point2f(256.f, 256.f), 5., .91);
    const auto alignment = stage * cv::Matx33d(m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), 0., 0., 1.);
    cv::Mat generatorInput;
    cv::warpAffine(aligned, generatorInput, alignment, {512, 512}, cv::INTER_CUBIC, cv::BORDER_REFLECT_101);
    const auto generated = screenModelImage(models / L"gfpgan-v1.4-fp32.onnx", generatorInput, true, preferGpu);
    cv::Matx23d inverse;
    cv::invertAffineTransform(alignment, inverse);
    cv::Mat moved;
    cv::warpAffine(generated, moved, inverse, {512, 512}, cv::INTER_CUBIC, cv::BORDER_REFLECT_101);
    return ScreenPortraitResult{screen::mergeCameraPortrait(aligned, moved), alignment};
}

PortraitMotionResult restorePortraitMotion(const cv::Mat& source, const std::filesystem::path& models,
                                           std::optional<cv::Matx23d> sourceToAligned, bool preferGpu) {
    if (source.empty() || source.type() != CV_8UC3) {
        throw std::invalid_argument("Portrait motion restoration requires an 8-bit color image.");
    }
    if (!sourceToAligned) {
        sourceToAligned = largestPortraitAlignment(source, models, preferGpu);
        if (!sourceToAligned)
            throw std::runtime_error("No face detected for portrait motion restoration.");
    }
    const auto affine = *sourceToAligned;
    const double scale = std::hypot(affine(0, 0), affine(0, 1));
    if (!cv::checkRange(cv::Mat(affine)) || !(scale > 0.) ||
        std::abs(affine(0, 0) - affine(1, 1)) > scale * 1.e-6 ||
        std::abs(affine(0, 1) + affine(1, 0)) > scale * 1.e-6) {
        throw std::invalid_argument("Portrait alignment must be a finite similarity transform.");
    }
    cv::Matx23d inverse;
    cv::invertAffineTransform(affine, inverse);
    const auto center = inverse * cv::Vec3d(256., 270., 1.);
    if (!(center[0] >= 0 && center[0] < source.cols && center[1] >= 0 && center[1] < source.rows)) {
        throw std::invalid_argument("Portrait alignment centers outside the source image.");
    }

    constexpr int modelSize = 256;
    const int side = cvRound(std::clamp(630. / scale, 256., 960.));
    const int left = cvRound(center[0]) - side / 2;
    const int top = cvRound(center[1]) - side / 2;
    const cv::Matx23d toContext(1., 0., -left, 0., 1., -top);
    cv::Mat region, patch, aligned;
    cv::warpAffine(source, region, toContext, {side, side}, cv::INTER_NEAREST, cv::BORDER_REFLECT_101);
    cv::resize(region, patch, {modelSize, modelSize}, 0., 0., cv::INTER_AREA);
    cv::warpAffine(source, aligned, affine, {portraitSize, portraitSize}, cv::INTER_LINEAR,
                   cv::BORDER_REFLECT_101);

    // Keep motion inference in the original shooting orientation. Only transport
    // the model's residual to the face coordinates.
    Inference model(models / L"restormer-rsblur-256.onnx", preferGpu);
    const std::vector<int64_t> shape{1, 3, modelSize, modelSize};
    if (model.inputNames().size() != 1 || model.inputShape(0) != shape) {
        throw std::runtime_error("Portrait motion model requires a fixed 256-pixel RGB input.");
    }
    const auto outputs = model.run(cv::dnn::blobFromImage(patch, 1. / 255., {}, {}, true));
    const auto tensor = outputs.at(0).GetTensorTypeAndShapeInfo();
    if (tensor.GetShape() != shape || tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("Portrait motion model returned an invalid RGB image.");
    }
    const auto* values = outputs[0].GetTensorData<float>();
    cv::Mat residual(modelSize, modelSize, CV_32FC3);
    for (int y = 0; y < modelSize; ++y) {
        for (int x = 0; x < modelSize; ++x) {
            const int index = y * modelSize + x;
            const int edge = std::min({x, y, modelSize - 1 - x, modelSize - 1 - y});
            const float weight = std::clamp((edge - 8) / 27.f, 0.f, 1.f);
            const auto sourcePixel = patch.at<cv::Vec3b>(y, x);
            auto& pixel = residual.at<cv::Vec3f>(y, x);
            for (int channel = 0; channel < 3; ++channel) {
                const auto prediction = values[(2 - channel) * modelSize * modelSize + index];
                if (!std::isfinite(prediction)) {
                    throw std::runtime_error("Portrait motion model returned a nonfinite pixel.");
                }
                pixel[channel] = weight * (std::clamp(prediction, 0.f, 1.f) - sourcePixel[channel] / 255.f);
            }
        }
    }

    const double pixelScale = double(side) / modelSize;
    const double offset = (pixelScale - 1.) / 2.;
    const cv::Matx33d fromPatch(pixelScale, 0., left + offset, 0., pixelScale, top + offset, 0., 0., 1.);
    const cv::Matx23d patchToAligned = affine * fromPatch;
    cv::Mat correction, result;
    cv::warpAffine(residual, correction, patchToAligned, aligned.size(), cv::INTER_LINEAR);
    aligned.convertTo(result, CV_32FC3, 1. / 255.);
    result += correction;
    result.convertTo(aligned, CV_8UC3, 255.);
    return {std::move(aligned), affine, side};
}

struct VideoPortraitRestorer::State {
    struct Previous {
        Face face;
        cv::Mat residual;
    };

    explicit State(const std::filesystem::path& models)
        : detector(models / L"scrfd_10g_bnkps.onnx"), net(models / L"gfpgan-v1.4-fp32.onnx") {}

    Inference detector;
    Inference net;
    std::vector<Previous> previous;
};

VideoPortraitRestorer::VideoPortraitRestorer(const std::filesystem::path& models)
    : state_(std::make_unique<State>(models)) {}

VideoPortraitRestorer::~VideoPortraitRestorer() = default;

std::pair<cv::Mat, int> VideoPortraitRestorer::restore(const cv::Mat& source) {
    auto result = source.clone();
    std::vector<State::Previous> current;
    for (auto& face : findFaces(state_->detector, source, std::nullopt)) {
        auto pixels = inferPortrait(state_->net, face.crop);
        auto& previous = state_->previous;
        auto match = previous.end();
        double nearest = std::min(face.bounds.width, face.bounds.height) * .45;
        for (auto candidate = previous.begin(); candidate != previous.end(); ++candidate) {
            const auto old = candidate->face.bounds;
            const auto now = face.bounds;
            const auto distance = std::hypot(cv::norm(old.tl() - now.tl()), cv::norm(old.br() - now.br()));
            if (distance < nearest) {
                nearest = distance;
                match = candidate;
            }
        }
        if (match != previous.end()) {
            const auto before = match->face.crop;
            if (cv::norm(face.crop, before, cv::NORM_L1) / (face.crop.total() * 3.) <= 24) {
                cv::Mat nowGray, beforeGray, flow;
                cv::cvtColor(face.crop, nowGray, cv::COLOR_BGR2GRAY);
                cv::cvtColor(before, beforeGray, cv::COLOR_BGR2GRAY);
                cv::calcOpticalFlowFarneback(nowGray, beforeGray, flow, .5, 2, 13, 2, 5, 1.1, 0);
                auto map = flow.clone();
                for (int row = 0; row < map.rows; ++row) {
                    for (int col = 0; col < map.cols; ++col) map.at<cv::Vec2f>(row, col) += cv::Vec2f(float(col), float(row));
                }
                cv::Mat alignedSource, alignedDetail;
                cv::remap(beforeGray, alignedSource, map, {}, cv::INTER_LINEAR);
                cv::remap(match->residual, alignedDetail, map, {}, cv::INTER_LINEAR);
                for (int row = 0; row < pixels.rows; ++row) {
                    for (int col = 0; col < pixels.cols; ++col) {
                        const int delta = int(nowGray.at<uchar>(row, col)) - alignedSource.at<uchar>(row, col);
                        if (std::abs(delta) >= 9 || cv::norm(flow.at<cv::Vec2f>(row, col)) >= 10) continue;
                        const auto original = face.crop.at<cv::Vec3b>(row, col);
                        const auto detail = alignedDetail.at<cv::Vec3f>(row, col);
                        auto& pixel = pixels.at<cv::Vec3b>(row, col);
                        for (int channel = 0; channel < 3; ++channel) {
                            pixel[channel] = cv::saturate_cast<uchar>((original[channel] + detail[channel]) * .2f
                                                                   + pixel[channel] * .8f);
                        }
                    }
                }
            }
            previous.erase(match);
        }
        cv::Mat residual;
        cv::subtract(pixels, face.crop, residual, cv::noArray(), CV_32F);
        composite(result, face, pixels);
        current.push_back({std::move(face), std::move(residual)});
    }
    state_->previous = std::move(current);
    return {std::move(result), static_cast<int>(state_->previous.size())};
}

namespace {

cv::Rect faceBox(const Detection& face, const cv::Mat& image) {
    const int x = static_cast<int>(std::floor(face.box.x));
    const int y = static_cast<int>(std::floor(face.box.y));
    const int right = static_cast<int>(std::ceil(face.box.br().x));
    const int bottom = static_cast<int>(std::ceil(face.box.br().y));
    return cv::Rect(x, y, right - x, bottom - y) & cv::Rect(0, 0, image.cols, image.rows);
}

float faceQuality(const cv::Mat& crop, const Detection& detection) {
    const auto clamp = [](double value) { return std::clamp(value, 0., 1.); };
    cv::Mat pixels, laplacian;
    cv::cvtColor(crop, pixels, cv::COLOR_BGR2GRAY);
    cv::Laplacian(pixels, laplacian, CV_32F);
    cv::Scalar mean, deviation;
    cv::meanStdDev(laplacian, mean, deviation);
    const double variance = deviation[0] * deviation[0];
    const auto& p = detection.landmarks;
    const double eyes = std::max(cv::norm(p[1] - p[0]), 1e-6);
    const double nose = (p[2].x - p[0].x) / std::max(p[1].x - p[0].x, 1e-6f);
    const double yaw = std::min(std::abs(nose - .5) / .55, 1.);
    const double tilt = std::min(std::abs(p[1].y - p[0].y) / (eyes * .35), 1.);
    const double vertical = clamp(((p[3].y + p[4].y) * .5 - p[2].y) / (eyes * .75));
    const std::array parts{
        clamp(variance / (variance + 100)), clamp((1-yaw)*.65 + (1-tilt)*.2 + vertical*.15),
        clamp((std::min(detection.box.width,detection.box.height)-20)/80),
        clamp((detection.score-.45)/.55), clamp(1-std::abs(cv::mean(pixels)[0]-127.5)/127.5)
    };
    constexpr std::array weights{.28, .27, .20, .15, .10};
    double result = 1.;
    for (size_t i = 0; i < parts.size(); ++i) result *= std::pow(std::max(parts[i], .05), weights[i]);
    return static_cast<float>(clamp(result));
}

cv::Mat arcFaceCrop(const cv::Mat& image, const Detection& face, int size) {
    const std::vector<cv::Point2f> points(face.landmarks.begin(), face.landmarks.end());
    std::vector<cv::Point2f> target{{38.2946f,51.6963f},{73.5318f,51.5014f},{56.0252f,71.7366f},
                                    {41.5493f,92.3655f},{70.7299f,92.2041f}};
    for (auto& point : target) point *= size / 112.f;
    auto transform = cv::estimateAffinePartial2D(points, target, cv::noArray(), cv::LMEDS);
    if (transform.empty() || !cv::checkRange(transform)) return {};
    transform.convertTo(transform,CV_32F);
    cv::Mat crop;
    cv::warpAffine(image,crop,transform,{size,size});
    return crop;
}

}

struct FaceEngine::State {
    State(const std::filesystem::path& models, FaceSettings config)
        : settings(std::move(config)), detector(models / L"scrfd_10g_bnkps.onnx"),
          embedder(models / (settings.profile == "lvface-b" ? L"LVFace-B_Glint360K.onnx" : L"glintr100.onnx")) {
        const auto shape = embedder.inputShape(0);
        size = shape.size() == 4 && shape.back() > 0 ? static_cast<int>(shape.back()) : 112;
    }
    FaceSettings settings;
    ModelSession detector, embedder;
    int size{};

    Feature embed(const cv::Mat& crop) {
        const auto infer = [&](const cv::Mat& pixels) {
            auto output = embedder.run(cv::dnn::blobFromImage(pixels,1./127.5,{size,size},
                                                             {127.5,127.5,127.5},true));
            const auto count = output.at(0).GetTensorTypeAndShapeInfo().GetElementCount();
            const auto* data = output[0].GetTensorData<float>();
            if (!count) throw std::runtime_error("人脸模型返回空特征。");
            return Feature(data,data+count);
        };
        auto feature = infer(crop);
        if (settings.mirror) {
            cv::Mat flipped;
            cv::flip(crop,flipped,1);
            const auto other = infer(flipped);
            if (other.size() != feature.size()) throw std::runtime_error("镜像特征维度不符。");
            for (size_t i = 0; i < feature.size(); ++i) feature[i] += other[i];
        }
        return normalized(std::move(feature));
    }
};

FaceEngine::FaceEngine(const std::filesystem::path& models, FaceSettings settings)
    : state_(std::make_unique<State>(models, std::move(settings))) {}
FaceEngine::~FaceEngine() = default;
const FaceSettings& FaceEngine::settings() const { return state_->settings; }

std::vector<FaceObservation> FaceEngine::faces(const cv::Mat& image) {
    std::vector<FaceObservation> result;
    for (const auto& found : detect(state_->detector,image,state_->settings.threshold)) {
        const auto box = faceBox(found,image);
        if (std::min(box.width,box.height) < state_->settings.minimumSize) continue;
        auto crop = arcFaceCrop(image,found,state_->size);
        if (crop.empty()) continue;
        const auto quality = faceQuality(crop,found);
        if (quality < state_->settings.minimumQuality) continue;
        auto feature = state_->embed(crop);
        result.push_back({box,std::move(crop),std::move(feature),quality});
    }
    return result;
}

FaceObservation FaceEngine::reference(const cv::Mat& image) {
    auto candidates = detect(state_->detector,image,std::min(state_->settings.threshold,.25f));
    for (const double border : {.25,.5}) {
        if (!candidates.empty()) break;
        const int pixels = std::max(1,cvRound(std::max(image.rows,image.cols)*border));
        cv::Mat padded;
        cv::copyMakeBorder(image,padded,pixels,pixels,pixels,pixels,cv::BORDER_CONSTANT,cv::Scalar(127,127,127));
        for (auto found : detect(state_->detector,padded,std::min(state_->settings.threshold,.25f))) {
            found.box.x -= pixels;
            found.box.y -= pixels;
            const auto visible = faceBox(found,image);
            if (visible.area() < found.box.area()*.55) continue;
            for (auto& point : found.landmarks) point -= cv::Point2f(float(pixels),float(pixels));
            candidates.push_back(found);
        }
    }
    if (candidates.size() != 1) throw std::runtime_error("参考图应包含一张可用人脸。");
    const auto& found = candidates.front();
    auto crop = arcFaceCrop(image,found,state_->size);
    if (crop.empty()) throw std::runtime_error("参考图人脸关键点无法对齐。");
    const auto quality = faceQuality(crop,found);
    if (quality < state_->settings.enrollmentQuality) throw std::runtime_error("参考图人脸质量低于录入门槛。");
    auto feature = state_->embed(crop);
    return {faceBox(found,image),std::move(crop),std::move(feature),quality};
}

}
