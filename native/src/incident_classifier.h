#pragma once

#include "storage.h"

namespace visual::incident {

using Strings = std::vector<std::string>;

struct Classification {
    Strings categories;
    Strings evidence;
    Strings conflicts;
    bool review{};
};

const Strings& caseCategories();
std::string primaryCategory(const Strings& categories);
Classification classify(const Json& record);

}
