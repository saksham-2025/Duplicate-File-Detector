#pragma once

#include <vector>
#include "fileinfo.h"
#include "stats.h"

std::vector<std::vector<FileInfo>> findDuplicates(
    const std::vector<FileInfo>& files , ScanStats &stats);
