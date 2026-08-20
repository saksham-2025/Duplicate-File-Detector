#pragma once

#include <filesystem>



struct FileInfo
{
    std::filesystem::path path;
    uintmax_t size;
};