#pragma once

#include "incident_classifier.h"

#include <atomic>

namespace visual::incident {

struct Cell {
    size_t column{};
    std::string value;
    bool numeric{};
    std::string format;
};

struct SheetRow {
    size_t number{};
    std::vector<Cell> cells;
};

struct Sheet {
    std::string name;
    std::vector<SheetRow> rows;
    bool date1904{};
};

struct ExportSheet {
    std::string name;
    std::vector<Json> rows;
};

struct Part {
    std::wstring name;
    std::wstring type;
    std::string data;
};

struct Relationship {
    std::wstring source;
    std::wstring target;
    std::wstring id;
    std::wstring type;
};

const Cell& cellAt(const SheetRow& row,size_t column);
std::string trim(std::string_view text);
std::string normalizeTime(std::string_view text,bool numeric=false,bool date1904=false);
std::string xmlEscape(std::string_view input);
std::vector<Sheet> readWorkbook(const std::filesystem::path& source,const std::atomic<bool>& cancel);
void writeWorkbook(const std::filesystem::path& target,const std::vector<ExportSheet>& sheets);
void writePackage(const std::filesystem::path& target,const std::vector<Part>& parts,
                  const std::vector<Relationship>& relationships);

}
