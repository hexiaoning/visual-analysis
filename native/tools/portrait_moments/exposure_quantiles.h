#pragma once

#include <array>
#include <filesystem>
#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>
#include <string>

namespace portrait_moments {

using ExposureBank = std::array<cv::Mat, 4>;
using QuantileExposureBanks = std::array<ExposureBank, 3>;

class ExposureQuantiles {
public:
    ExposureQuantiles(ov::Core& core, const std::filesystem::path& quantiles,
                      const std::filesystem::path& landmarks, const std::string& device);
    QuantileExposureBanks generate(const cv::Mat& observed, const ExposureBank& anchors, const ExposureBank& detailed);

private:
    std::array<cv::Point2f, 98> describe(const cv::Mat& face);
    ov::InferRequest quantiles_;
    ov::InferRequest landmarks_;
    std::string quantile_device_;
    std::string landmark_device_;
};

} // namespace portrait_moments
