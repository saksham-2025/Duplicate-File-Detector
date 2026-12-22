#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include "fileinfo.h"
#include "stats.h"

struct DuplicateGroup {
    size_t groupId = 0;
    std::string sha256;
    uintmax_t size = 0;
    uintmax_t recoverableBytes = 0;
    std::vector<std::filesystem::path> paths;
};

std::vector<DuplicateGroup> detectDuplicates(
    std::vector<FileInfo>& files,
    ScanStats& stats,
    bool hashDocs = false
);
