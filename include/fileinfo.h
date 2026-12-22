#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

enum class HashStatus {
    NotHashed,
    Hashed,
    SkippedUniqueSize,
    ReadError
};

struct FileInfo {
    std::filesystem::path path;
    uintmax_t size = 0;
    std::string extension;
    std::string lastModifiedUtc;
    std::optional<std::string> sha256;
    HashStatus hashStatus = HashStatus::NotHashed;
    std::optional<size_t> duplicateGroupId;
};
