#pragma once

#include <vector>
#include <filesystem>

#include "fileinfo.h"
#include "stats.h"

void generateReport(
    const std::vector<std::vector<FileInfo>>& duplicates,
    const ScanStats& stats,
    const std::filesystem::path& outputPath
);
std::string formatBytes(uintmax_t bytes);