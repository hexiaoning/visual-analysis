#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <vector>
#include <opencv2/core.hpp>

namespace portrait_selection {

struct ShortExposureBounds {
    cv::Mat lower;
    cv::Mat upper;
};

class ShortExposureCamera {
public:
    static constexpr int max_weight = 1'000'000;

    ShortExposureCamera(int short_weight, int long_weight, int companion_tolerance);

    ShortExposureBounds bounds(const cv::Mat& observed, int capture_tolerance = 0) const;
    cv::Mat replay(const cv::Mat& short_frame, const cv::Mat& long_frame) const;
    cv::Mat companion(const cv::Mat& observed, const cv::Mat& short_frame) const;

private:
    friend class ShortExposurePair;
    struct Interval { int low; int high; };
    using Levels = std::array<Interval, 256>;

    ShortExposureCamera(int short_weight, int long_weight, int companion_tolerance, int short_frames);
    Levels short_values(int capture_tolerance, int maximum_sum) const;
    int closest_companion(int observed, int short_sum) const;

    int short_weight_;
    int long_weight_;
    int total_weight_;
    std::array<Interval, 256> sums_{};
    std::array<Interval, 256> long_values_{};

    int render_level(int short_pixel, int long_pixel) const;
};

struct ShortExposurePairProjection {
    cv::Mat first;
    cv::Mat second;
    cv::Mat companion;
    bool used_gpu = false;
};

// Two co-located RGB8 short exposures have the same weight and share one long exposure.
// Four registered short frames. Pair 0 uses frames 0 and 3, pair 1 uses 1 and 2.
struct SharedExposureProjection {
    std::array<cv::Mat, 4> frames;
    std::array<cv::Mat, 2> companions;
    std::array<std::size_t, 2> changed_channels{};
    std::array<int, 2> peak_error{};
    std::size_t modified_channels = 0;
    std::size_t constrained_channels = 0;
    std::size_t phase_refined_channels = 0;
};

class ShortExposurePair {
public:
    static constexpr int max_mean_block_side = 64;
    ShortExposurePair(int short_weight, int long_weight, int companion_tolerance);

    ShortExposurePairProjection project(const cv::Mat& observed, const cv::Mat& first, const cv::Mat& second,
                                        int capture_tolerance, std::size_t channel_budget) const;
    cv::Mat replay(const ShortExposurePairProjection& frames) const;
    // Fit a common correction, then optionally refine phases at fixed exposure-pair sums.
    SharedExposureProjection project_shared(const cv::Mat& observed, const cv::Mat& valid,
                                            const std::array<cv::Mat, 4>& bases,
                                            const std::array<cv::Mat, 4>& proposals, int capture_tolerance,
                                            std::size_t channel_budget,
                                            std::optional<int> retained_separation = std::nullopt,
                                            std::optional<int> mean_block_side = std::nullopt) const;

private:
    ShortExposureCamera camera_;
    cv::Mat companion_by_sum_;
};

class ShortExposureCover {
public:
    ShortExposureCover(const cv::Mat& observed, const ShortExposureCamera& camera,
                       int capture_tolerance, std::size_t channel_budget,
                       cv::Point short_offset = {}, const cv::Mat& valid = {});

    const ShortExposureBounds& exact_bounds() const { return exact_; }
    const ShortExposureBounds& allowed_bounds() const { return allowed_; }
    cv::Mat project(const cv::Mat& proposal) const;
    cv::Mat short_frame_on_sensor(const cv::Mat& short_frame) const;

    cv::Mat first_cell(int width) const;
    void validate_cell(const cv::Mat& cursor, int width) const;
    bool advance_cell(cv::Mat& cursor, int width) const;
    cv::Mat representative(const cv::Mat& cursor, int width) const;

private:
    struct CellRange { int first; int last; int exact_first; int exact_last; };

    CellRange cell_range(std::size_t channel, int width) const;
    static bool requires_error(const CellRange& range, int digit);
    void reset_suffix(cv::Mat& cursor, std::size_t start, int width, std::size_t allowance) const;

    cv::Mat observed_;
    cv::Mat valid_;
    const std::size_t channel_budget_;
    cv::Rect sensor_overlap_;
    cv::Rect short_overlap_;
    ShortExposureBounds exact_;
    ShortExposureBounds allowed_;
};

} // namespace portrait_selection
