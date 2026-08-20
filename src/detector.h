#pragma once

#include <vector>
#include "fileinfo.h"

std::vector<std::vector<FileInfo>> findDuplicates(
    const std::vector<FileInfo>& files
);