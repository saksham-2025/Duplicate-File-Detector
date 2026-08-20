#pragma once

#include <cstddef>
#include <cstdint>

struct ScanStats
{
    size_t filesScanned = 0;
    size_t candidateFiles = 0;
    size_t duplicateGroups = 0;
    size_t duplicateFiles = 0;
    uintmax_t recoverableBytes = 0;
};