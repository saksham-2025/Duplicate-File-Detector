#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>
#include "fileinfo.h"

std::vector<FileInfo> scanDirectory(
    const std::filesystem::path& directory,
    bool& success,
    size_t& skippedEntries
);
