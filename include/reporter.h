#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "detector.h"
#include "stats.h"

bool generateReport(
    const std::vector<DuplicateGroup>& duplicates,
    const ScanStats& stats,
    const std::filesystem::path& outputPath
);
std::string formatBytes(uintmax_t bytes);
