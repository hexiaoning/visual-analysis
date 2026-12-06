#pragma once

#include <filesystem>
#include <Windows.h>

namespace visual {

HWND createIncidentWorkspace(HWND parent,const std::filesystem::path& models,const std::filesystem::path& worker);
bool requestIncidentWorkspaceClose(HWND workspace);

}
