#pragma once

#include "incident_service.h"

namespace visual::incident {

struct Dashboard {
    std::array<std::filesystem::path,3> images;
    std::filesystem::path deck,html;
};

const Strings& dashboardPages();
void exportAnalysis(const std::filesystem::path& target,const Analysis& analysis);
void exportStatistics(const std::filesystem::path& target,const Statistics& stats,const Strings& sources={});
Dashboard exportDashboard(const std::filesystem::path& folder,const std::string& station,const std::string& month,
                          const std::atomic<bool>& cancel,const Progress& progress);
Json verify(const Json& request,const std::atomic<bool>& cancel);

}
