#pragma once

#include <filesystem>

namespace fs = std::filesystem;

struct FileInfo
{
    fs::path path;
    uintmax_t size;
};