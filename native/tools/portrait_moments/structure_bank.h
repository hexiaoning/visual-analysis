#pragma once
#include "sharp_views.h"
#include <filesystem>

namespace portrait_moments {
// Local research only. A bank contains recoverable luminance samples.
class StructureBank {
  public:
    using Reader = cv::Mat (*)(const std::filesystem::path&);
    static void fit(const std::filesystem::path& pairedDirectory,
                    const std::filesystem::path& file, Reader read);
    explicit StructureBank(const std::filesystem::path& file);
    std::vector<SharpView> expand(const cv::Mat& raw, const std::vector<SharpView>& base) const;
  private:
    cv::Mat templates;
    std::array<cv::Mat, 4> index;
};
bool assessStructure(const cv::Mat& raw, SharpView& view);
}
