#include "operations.h"
#include "supported_crop.h"
#include "incident_reports.h"
#include "block_portrait.h"
#include "people.h"
#include "vehicle.h"
#include "media_operations.h"
#include "plate_video.h"
#include "local_images.h"
#include "../tools/portrait_screen/screen_restore.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <windows.h>
#include <opencv2/imgproc.hpp>

namespace visual {

bool DetectionPreview::wait(const std::atomic<bool>& cancel) const {
    using namespace std::chrono_literals;
    while(paused && !cancel) std::this_thread::sleep_for(25ms);
    return !cancel;
}

bool DetectionPreview::refreshDue() const {
    return std::chrono::steady_clock::now()>=nextRefresh;
}

void DetectionPreview::update(const cv::Mat& image, int index, int detections) {
    nextRefresh=std::chrono::steady_clock::now()+std::chrono::milliseconds(67);
    cv::Mat resized, bgra;
    const auto ratio=std::min(1.,800./std::max(image.cols,image.rows));
    if(ratio<1.) cv::resize(image,resized,{std::max(1,cvRound(image.cols*ratio)),std::max(1,cvRound(image.rows*ratio))},
                           0,0,cv::INTER_AREA);
    else resized=image;
    cv::cvtColor(resized,bgra,cv::COLOR_BGR2BGRA);
    std::lock_guard lock(mutex);
    latest={std::move(bgra),index,detections};
}

DetectionPreview::Frame DetectionPreview::current() {
    std::lock_guard lock(mutex);
    return latest;
}

namespace {

template<class Variants>
Json writePortraitVariants(const std::filesystem::path& output, const Variants& variants,
                           const std::atomic<bool>& cancel) {
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto staging = output.parent_path() /
        (L".visual-screen-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(tick));
    if (!std::filesystem::create_directories(staging))
        throw std::runtime_error("Could not reserve a portrait staging directory");
    Json saved = Json::array();
    std::vector<cv::Mat> written;
    try {
        for (const auto& [name, crop] : variants) {
            if (crop.empty()) continue;
            if (std::any_of(written.begin(), written.end(), [&](const auto& other) {
                return cv::norm(crop, other, cv::NORM_INF) == 0.;
            })) continue;
            const auto filename = std::string(name) + ".png";
            writePng(staging / filename, crop);
            written.push_back(crop);
            saved.push_back({{"variant", name}, {"output", pathText(output / filename)}});
        }
        if (cancel)
            throw std::runtime_error("Portrait restoration canceled");
        if (!MoveFileExW(staging.c_str(), output.c_str(), MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("Could not publish a new portrait output directory");
    } catch (...) {
        std::error_code cleanup;
        for (const auto& variant : variants)
            std::filesystem::remove(staging / (std::string(variant.first) + ".png"), cleanup);
        std::filesystem::remove(staging, cleanup);
        throw;
    }
    return saved;
}

Json describeBlockCamera(BlockPortraitCamera camera) {
    return {{"kind", "block-mean-rgb8-v1"}, {"gain_numerator", camera.gainNumerator},
            {"gain_denominator", camera.gainDenominator}, {"offset", camera.offset}};
}

Json portraitBlock(const Json& request, const std::filesystem::path& models, const std::atomic<bool>& cancel) {
    const auto source = readImage(textPath(request.at("input").get<std::string>()));
    const auto output = localPath(textPath(request.at("output").get<std::string>()));
    if (std::filesystem::exists(output))
        throw std::invalid_argument("Block portrait output must be a new directory");
    if (cancel)
        throw std::runtime_error("Block portrait restoration canceled");
    const bool inferGain = request.value("infer_gain", false);
    const bool gainSweep = request.value("gain_sweep", false);
    if (inferGain && (request.contains("gain_numerator") || request.contains("gain_denominator")))
        throw std::invalid_argument("Inferred block portrait gain cannot be combined with an explicit gain");
    if (gainSweep && !inferGain)
        throw std::invalid_argument("Block portrait gain sweep requires infer_gain");
    const auto cameraParameter = [&](const char* key, int fallback, int minimum, int maximum) {
        const auto entry = request.find(key);
        if (entry == request.end())
            return fallback;
        if (!entry->is_number_integer() || entry->get<double>() < minimum || entry->get<double>() > maximum)
            throw std::invalid_argument(std::string("Invalid block portrait camera parameter: ") + key);
        return entry->get<int>();
    };
    const BlockPortraitCamera camera{cameraParameter("gain_numerator", 1, 1, 1000000),
                                     cameraParameter("gain_denominator", 1, 1, 1000000),
                                     cameraParameter("offset", 0, -255, 255)};
    const double radius = request.value("appearance_radius", .10);
    if (!std::isfinite(radius) || radius < 0. || radius > 2.)
        throw std::invalid_argument("Invalid appearance radius for block portrait");
    const auto begin = std::chrono::steady_clock::now();
    const auto profiles = inferGain ? proposeBlockPortraitGains(source, camera.offset, gainSweep)
                                    : std::vector<BlockPortraitCamera>{camera};
    const bool recoverHighlights = request.value("recover_highlights", false);
    std::vector<cv::Mat> guides;
    std::vector<size_t> recoveredHighlights;
    for (const auto profile : profiles) {
        auto guide = blockPortraitGuide(source, profile, recoverHighlights);
        recoveredHighlights.push_back(guide.recoveredHighlightChannels);
        guides.push_back(std::move(guide.pixels));
    }
    const bool includePcflow = request.value("include_pcflow", false);
    if (!std::filesystem::is_regular_file(localPath(models / L"gfpgan-v1.4-fp32.onnx")) ||
        (includePcflow && !std::filesystem::is_regular_file(localPath(models / L"pcflow-bfr-fp32.onnx"))))
        throw std::invalid_argument("Block portrait requires the requested local GFPGAN or PCFlow weights");
    const bool preserveInnerFace = request.value("preserve_inner_face", false);
    const bool preferGpu = request.value("prefer_gpu", false);
    const bool mirrorAnchors = request.value("mirror_anchors", false);
    const bool independentEyes = request.value("independent_eyes", false);
    const auto anchors = [&] {
        if (!mirrorAnchors) {
            return inferGain ? inferBlockPortraitAnchorSets(guides, models, includePcflow, preferGpu, cancel)
                             : std::vector<PortraitVariants>{inferBlockPortraitAnchors(guides.front(), models, includePcflow, preferGpu, cancel)};
        }

        std::vector<cv::Mat> views;
        views.reserve(2 * guides.size());
        for (const auto& guide : guides) {
            views.push_back(guide);
            cv::Mat reflected;
            cv::flip(guide, reflected, 1);
            views.push_back(std::move(reflected));
        }
        auto inferred = inferBlockPortraitAnchorSets(views, models, includePcflow, preferGpu, cancel);
        std::vector<PortraitVariants> result;
        result.reserve(guides.size());
        for (size_t i = 0; i < inferred.size(); i += 2) {
            auto& group = result.emplace_back(std::move(inferred[i]));
            for (const auto& [name, reflected] : inferred[i + 1]) {
                cv::Mat restored;
                cv::flip(reflected, restored, 1);
                group.emplace_back(name + "-mirror", std::move(restored));
            }
        }
        return result;
    }();
    PortraitVariants retained;
    std::map<std::string, BlockPortraitCamera> replayCameras;
    Json exposures = Json::array();
    size_t generated = 0, incompatibleFace = 0;
    double bankRadius = 0.;
    for (size_t i = 0; i < profiles.size(); ++i) {
        const auto profile = profiles[i];
        const auto baseAnchorCount = mirrorAnchors ? anchors[i].size()/2 : anchors[i].size();
        auto bank = buildBlockPortraitBank(source, profile, anchors[i], radius, cancel, preserveInnerFace,
                                           independentEyes, baseAnchorCount);
        generated += bank.generated;
        incompatibleFace += bank.incompatibleFace;
        bankRadius = std::max(bankRadius, bank.measuredRadius);
        if (inferGain) {
            exposures.push_back({{"camera", describeBlockCamera(profile)}, {"generated", bank.generated},
                                 {"incompatible_face_candidates", bank.incompatibleFace}});
            if (recoverHighlights)
                exposures.back()["recovered_highlight_channels"] = recoveredHighlights[i];
            const auto prefix = "gain-" + std::to_string(profile.gainNumerator) + "-" + std::to_string(profile.gainDenominator) + "-";
            for (auto& variant : bank.retained) {
                variant.first = prefix + variant.first;
                replayCameras.emplace(variant.first, profile);
            }
        }
        for (auto& variant : bank.retained)
            retained.push_back(std::move(variant));
    }
    if (retained.empty())
        throw std::runtime_error("No generated portrait is compatible with the observation and protected face pixels");
    auto variants = writePortraitVariants(output, retained, cancel);
    if (inferGain) {
        for (auto& variant : variants)
            variant["camera"] = describeBlockCamera(replayCameras.at(variant.at("variant").get<std::string>()));
    }
    Json result{{"output", pathText(output)}, {"variants", std::move(variants)},
                {"generated", generated}, {"measured_bank_radius", bankRadius},
                {"requested_bank_radius", radius}, {"block_side", 512/source.rows},
                {"exact_replay_verified", true}, {"original_appearance_coverage", "unverified"},
                {"preserve_inner_face", preserveInnerFace}, {"incompatible_face_candidates", incompatibleFace},
                {"mirror_anchors", mirrorAnchors}, {"independent_eyes", independentEyes},
                {"elapsed_ms", std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - begin).count()}};
    if (inferGain) {
        result["gain_hypotheses"] = std::move(exposures);
        result["gain_sweep"] = gainSweep;
    } else {
        result["camera"] = describeBlockCamera(camera);
    }
    if (recoverHighlights)
        result["recovered_highlight_channels"] = std::accumulate(recoveredHighlights.begin(), recoveredHighlights.end(), size_t{0});
    return result;
}

std::optional<cv::Matx23d> suppliedPortraitAlignment(const Json& request) {
    const auto supplied = request.find("source_to_aligned");
    if (supplied == request.end())
        return std::nullopt;
    const auto m = supplied->get<std::array<std::array<double, 3>, 2>>();
    return cv::Matx23d(m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]);
}

Json portraitMotion(const Json& request, const std::filesystem::path& models, const std::atomic<bool>& cancel) {
    const auto source = readImage(textPath(request.at("input").get<std::string>()));
    auto output = localPath(textPath(request.at("output").get<std::string>()));
    if (output.extension() != L".png") {
        throw std::invalid_argument("Portrait motion output must be a .png file.");
    }
    if (cancel) throw std::runtime_error("Portrait motion restoration canceled.");
    localPath(models / L"restormer-rsblur-256.onnx");
    const auto affine = suppliedPortraitAlignment(request);
    const auto begin = std::chrono::steady_clock::now();
    const auto result = restorePortraitMotion(source, models, affine, request.value("prefer_gpu", false));
    if (cancel) throw std::runtime_error("Portrait motion restoration canceled.");
    writePng(output, result.pixels);
    const auto& matrix = result.sourceToAligned;
    return {{"output", pathText(output)}, {"width", result.pixels.cols}, {"height", result.pixels.rows},
            {"context_pixels", result.contextPixels},
            {"source_to_aligned", {{matrix(0,0), matrix(0,1), matrix(0,2)},
                                    {matrix(1,0), matrix(1,1), matrix(1,2)}}},
            {"elapsed_ms", std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count()}};
}

void validateScreenTransform(const cv::Matx23d& affine, cv::Size source) {
    const double scale = std::hypot(affine(0, 0), affine(0, 1));
    if (!cv::checkRange(cv::Mat(affine)) || !(scale > 1.e-6) ||
        std::abs(affine(0, 0) - affine(1, 1)) > 1.e-6*scale ||
        std::abs(affine(0, 1) + affine(1, 0)) > 1.e-6*scale)
        throw std::invalid_argument("Screen portrait alignment must be a finite similarity transform");
    cv::Matx23d inverse;
    cv::invertAffineTransform(affine, inverse);
    const auto center = inverse * cv::Vec3d(256., 270., 1.);
    if (!(center[0] >= 0 && center[0] < source.width && center[1] >= 0 && center[1] < source.height))
        throw std::invalid_argument("Screen portrait alignment centers outside the source");
}

// Keep the original pixel grid while limiting phase averaging memory on large captures.
cv::Rect screenViewport(cv::Size source, cv::Matx23d& affine) {
    constexpr int maximumSide = 2048;
    const cv::Rect full(cv::Point{}, source);
    if (source.width <= maximumSide && source.height <= maximumSide)
        return full;
    cv::Matx23d inverse;
    cv::invertAffineTransform(affine, inverse);
    const auto center = inverse * cv::Vec3d(256., 256., 1.);
    const int width = std::min(maximumSide, source.width), height = std::min(maximumSide, source.height);
    const int x = static_cast<int>(std::clamp(center[0] - width/2., 0., double(source.width-width)));
    const int y = static_cast<int>(std::clamp(center[1] - height/2., 0., double(source.height-height)));
    const auto shift = affine * cv::Vec3d(x, y, 1.);
    affine(0, 2) = shift[0];
    affine(1, 2) = shift[1];
    return {x, y, width, height};
}

Json portraitScreen(const Json& request, const std::filesystem::path& models, const std::atomic<bool>& cancel) {
    const auto source = readImage(textPath(request.at("input").get<std::string>()));
    const auto output = localPath(textPath(request.at("output").get<std::string>()));
    if (std::filesystem::exists(output))
        throw std::invalid_argument("Screen portrait output must be a new directory");
    if (cancel)
        throw std::runtime_error("Screen portrait restoration canceled");
    const auto begin = std::chrono::steady_clock::now();
    const bool preferGpu = request.value("prefer_gpu", false);
    const bool includeMoireCandidate = request.value("include_moire_candidate", false);
    if (includeMoireCandidate) {
        for (const auto* filename : {L"esdnet-tip-512.onnx", L"scrfd_10g_bnkps.onnx", L"gfpgan-v1.4-fp32.onnx"}) {
            if (!std::filesystem::is_regular_file(localPath(models / filename)))
                throw std::invalid_argument("The moiré candidate requires the local ESDNet, SCRFD and GFPGAN models");
        }
    }
    auto pose = suppliedPortraitAlignment(request);
    bool detectionRetry = false;
    if (!pose) {
        localPath(models / L"scrfd_10g_bnkps.onnx");
        if (includeMoireCandidate)
            pose = centeredScreenAlignment(source, models);
        if (!pose)
            pose = largestPortraitAlignment(source, models, preferGpu);
        if (!pose) {
            cv::Mat detectionView;
            cv::GaussianBlur(source, detectionView, {}, 1.5);
            pose = largestPortraitAlignment(detectionView, models, preferGpu);
            detectionRetry = true;
        }
        if (!pose)
            throw std::runtime_error("No face detected for screen portrait restoration");
    }
    validateScreenTransform(*pose, source.size());
    auto croppedPose = *pose;
    const auto roi = screenViewport(source.size(), croppedPose);
    const auto capture = source(roi).clone();
    const auto crop = screen::supportedCrop(capture, croppedPose);
    const auto& raw = crop.pixels;
    cv::Mat phase;
    const auto peaks = screen::detect(capture);
    if (peaks.periods.empty())
        phase = raw;
    else
        phase = screen::supportedCrop(screen::averagePeriods(capture, peaks), croppedPose).pixels;
    const auto decision = screen::selectBase(raw, raw, phase, peaks, croppedPose);
    const auto& previous = decision.usePhase ? phase : raw;
    const auto fine = screen::retainLowFrequencies(raw, phase, preferGpu);
    const auto scales = screen::emphasizeLuminanceScales(fine.image, preferGpu);
    cv::Mat mild;
    cv::addWeighted(fine.image, .75, scales.moderate, .25, 0., mild);

    cv::Mat representative = previous;
    Json replacement = nullptr;
    std::string replayUnavailable;
    try {
        const auto refined = screen::refineVeilRepresentative(capture, croppedPose, fine.image, previous, false);
        if (refined.restoredPart) {
            representative = refined.image;
            replacement = {{"protected_part", *refined.restoredPart}, {"tone", refined.tone},
                           {"replay_ratio", refined.replayRatio}, {"detail_ratio", refined.detailRatio}};
        }
    } catch (const std::invalid_argument& error) {
        replayUnavailable = error.what();
    }
    if (cancel)
        throw std::runtime_error("Screen portrait restoration canceled");
    std::optional<ScreenPortraitResult> moire;
    screen::ScreenScaleCandidates alignedScales;
    if (includeMoireCandidate) {
        const auto alignedPeaks = screen::detect(raw);
        const auto alignedPhase = screen::averagePeriods(raw, alignedPeaks);
        const auto alignedFine = screen::retainLowFrequencies(raw, alignedPhase, preferGpu);
        alignedScales = screen::emphasizeLuminanceScales(alignedFine.image, preferGpu);
        moire = restoreMoirePortrait(source, *pose, models, preferGpu, cancel);
    }
    std::array variants{
        std::pair{"representative", representative}, std::pair{"phase", phase}, std::pair{"fine", fine.image},
        std::pair{"mild", mild}, std::pair{"moderate", scales.moderate}, std::pair{"broad", scales.broad},
        std::pair{"contours", scales.contours},
        std::pair{"veil-eyes", screen::veilEyesCandidate(fine.image)},
        std::pair{"moire-portrait", moire ? moire->pixels : cv::Mat{}},
        std::pair{"aligned-moderate", alignedScales.moderate},
        std::pair{"aligned-broad", alignedScales.broad},
        std::pair{"aligned-contours", alignedScales.contours},
    };
    const int missing = cv::countNonZero(crop.outside);
    if (missing) {
        for (auto& variant : variants) {
            auto& pixels = variant.second;
            if (!pixels.empty()) {
                pixels = pixels.clone();
                raw.copyTo(pixels, crop.outside);
            }
        }
    }
    auto saved = writePortraitVariants(output, variants, cancel);
    const auto& m = *pose;
    Json result{{"output", pathText(output)}, {"variants", std::move(saved)}, {"replacement", replacement},
                {"screen_directions", peaks.periods.size()},
                {"detection_retry", detectionRetry},
                {"observed_fraction", 1.-double(missing)/raw.total()},
                {"preparation_device", fine.usedOpenCl || scales.usedOpenCl || alignedScales.usedOpenCl ? "opencl-gpu" : "cpu"},
                {"elapsed_ms", std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin).count()}, {"source_to_aligned",
                  {{m(0,0), m(0,1), m(0,2)}, {m(1,0), m(1,1), m(1,2)}}}};
    if (!replayUnavailable.empty())
        result["replay_unavailable"] = replayUnavailable;
    if (moire) {
        const auto& t = moire->alignedToGenerator;
        result["moire_aligned_to_generator"] = {{t(0,0), t(0,1), t(0,2)}, {t(1,0), t(1,1), t(1,2)}};
    } else if (includeMoireCandidate) {
        result["moire_unavailable"] = "No reliable face for realignment after demoiréing";
    }
    return result;
}

}

Json runOperation(const std::string& action,const Json& request,const std::filesystem::path& models,
                  const std::filesystem::path& worker,const std::atomic<bool>& cancel,DetectionPreview* preview,
                  FaceScanSession* faceQueue) {
    if(action=="incident.acceptance") return incident::verify(request,cancel);
    if(action=="vehicle.analyze") return analyzeVehicle(request,models,worker,cancel,preview);
    if(action=="plate.video") return plateVideo(request,cancel,preview);
    if(action=="portrait.motion") return portraitMotion(request,models,cancel);
    if(action=="portrait.block") return portraitBlock(request,models,cancel);
    if(action=="portrait.screen") return portraitScreen(request,models,cancel);
    if(action=="semantic.search" || action=="visual.search" || action=="objects.scan" || action=="face.scan" ||
       action=="hits.export") {
        return mediaOperation(action,request,models,cancel,preview,faceQueue);
    }
    return peopleOperation(action,request,models,cancel);
}

}
