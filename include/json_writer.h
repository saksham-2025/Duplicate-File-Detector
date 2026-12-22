#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "detector.h"
#include "fileinfo.h"
#include "stats.h"

std::string escapeJsonString(const std::string& value);

bool writeJsonManifest(
    const std::filesystem::path& outputPath,
    const std::filesystem::path& rootDirectory,
    const std::vector<FileInfo>& files,
    const std::vector<DuplicateGroup>& duplicateGroups,
    const ScanStats& stats,
    double elapsedSeconds,
    bool hashDocsEnabled
);
