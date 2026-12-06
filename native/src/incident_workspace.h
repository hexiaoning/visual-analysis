#pragma once

#include <filesystem>
#include <Windows.h>

namespace visual {

HWND createIncidentWorkspace(HWND parent,const std::filesystem::path& installation);
void activateIncidentWorkspace(HWND workspace);

}
