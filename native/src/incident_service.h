#pragma once

#include "incident_workbook.h"

#include <array>
#include <chrono>
#include <functional>

namespace visual::incident {

using Records = std::vector<Json>;
using Progress = std::function<void(const std::string&,int)>;
using Period = std::array<std::string,2>;

struct Analysis {
    Records rows;
    Json summary;
};

struct Statistics {
    std::array<Period,3> periods;
    Records rows;
    Json manual;
};

struct Territory {
    std::string zone,officer,places;
};

std::filesystem::path home();
const Strings& caseFields();
const Strings& statisticsFields();
const Strings& serviceFields();
std::string localDate();
std::chrono::sys_days parseDay(const std::string& text);
std::string dateText(std::chrono::sys_days day);
std::string describe(const Json& value);
Json categoryCounts(const Records& rows);
Json setting(const std::string& key,Json fallback={});
void remember(const std::string& key,const Json& value);
Records query(const Period& period);
std::vector<Territory> readTerritories(const std::filesystem::path& source,const std::atomic<bool>& cancel);
Strings workbookColumns(const std::filesystem::path& source,const std::atomic<bool>& cancel);
Analysis analyze(const std::vector<std::filesystem::path>& files,const std::vector<Territory>& territories,
                 const Json& mapping,const std::atomic<bool>& cancel,const Progress& progress);
void review(Records& rows,const std::vector<size_t>& indices,const std::string& mode,const std::string& category={});
void assign(Records& rows,const std::vector<size_t>& indices,const std::string& zone={},const std::string& officer={});
Statistics statistics(const Period& period);
Json statisticValues(const Json& row,const std::string& category,const Json& manual);
std::string statisticKey(const Json& row,const std::string& category,size_t period);
std::string statisticsKey(const Period& period);

}
