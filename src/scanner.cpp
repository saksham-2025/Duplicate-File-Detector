#include "scanner.h"

#include <cctype>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace std;

namespace fs = filesystem;

namespace {

#ifdef _WIN32
struct WindowsEntryInfo {
    bool ok = false;
    bool isDirectory = false;
    bool isReparsePoint = false;
    bool isDevice = false;
    ULONG reparseTag = 0;
    error_code error;
};

// GCC/libstdc++ on MinGW-w64 UCRT64 implements symlink_status() via _wstat64,
// which follows NTFS junctions and symlinks and reports them as directories.
// Query Win32 attributes and reparse tags directly without following targets.
WindowsEntryInfo inspectWindowsEntry(const fs::path& entryPath) {
    WindowsEntryInfo info;
    const DWORD attrs = GetFileAttributesW(entryPath.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        info.error = error_code(static_cast<int>(GetLastError()), system_category());
        return info;
    }

    info.ok = true;
    info.isDirectory = (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
    info.isReparsePoint = (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
    info.isDevice = (attrs & FILE_ATTRIBUTE_DEVICE) != 0;

    if (info.isReparsePoint) {
        WIN32_FIND_DATAW findData{};
        HANDLE handle = FindFirstFileW(entryPath.c_str(), &findData);
        if (handle != INVALID_HANDLE_VALUE) {
            if ((findData.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                info.reparseTag = findData.dwReserved0;
            }
            FindClose(handle);
        } else {
            // Keep isReparsePoint = true so directory reparse points fail closed.
            info.error = error_code(static_cast<int>(GetLastError()), system_category());
        }
    }

    return info;
}
#endif

string toLowerAscii(string value) {
    for (char& ch : value) {
        ch = static_cast<char>(tolower(static_cast<unsigned char>(ch)));
    }
    return value;
}

string formatFileTimeUtc(fs::file_time_type ftime, chrono::seconds epochOffset) {
    using namespace chrono;
    const auto sysDuration = duration_cast<system_clock::duration>(
        ftime.time_since_epoch() + epochOffset
    );
    const system_clock::time_point sysTime(sysDuration);
    const time_t rawTime = system_clock::to_time_t(sysTime);
    tm utcTime{};
#ifdef _WIN32
    if (gmtime_s(&utcTime, &rawTime) != 0) {
        return "";
    }
#else
    if (gmtime_r(&rawTime, &utcTime) == nullptr) {
        return "";
    }
#endif
    ostringstream oss;
    oss << put_time(&utcTime, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

// Computes the exact integer-second epoch offset between system_clock and
// file_time_type::clock once per scan so conversion does not jitter across
// whole-second boundaries between runs.
chrono::seconds computeFileToSystemEpochOffset() {
    using namespace chrono;
    const auto sysNow = duration_cast<microseconds>(system_clock::now().time_since_epoch());
    const auto fileNow = duration_cast<microseconds>(fs::file_time_type::clock::now().time_since_epoch());
    return round<seconds>(sysNow - fileNow);
}

} // namespace

vector<FileInfo> scanDirectory(
    const fs::path& directory,
    bool& success,
    size_t& skippedEntries
) {
    success = false;
    skippedEntries = 0;
    vector<FileInfo> files;

    error_code ec;
    const bool exists = fs::exists(directory, ec);
    if (ec) {
        cerr << "Failed to access path: " << directory.u8string()
             << " (" << ec.message() << ")\n";
        return files;
    }
    if (!exists) {
        cerr << "\033[1m" << "          PATH DOES NOT EXIST" << "\033[0m\n";
        return files;
    }

    const bool isDir = fs::is_directory(directory, ec);
    if (ec) {
        cerr << "Failed to inspect path: " << directory.u8string()
             << " (" << ec.message() << ")\n";
        return files;
    }
    if (!isDir) {
        cerr << "\033[1m" << "          PATH IS NOT A DIRECTORY" << "\033[0m\n";
        return files;
    }

    const chrono::seconds epochOffset = computeFileToSystemEpochOffset();

    // Explicit iterative DFS with non-recursive directory_iterator so that
    // permission-denied subdirectories set error_code and are counted accurately
    // instead of being silently dropped by skip_permission_denied.
    vector<fs::path> pendingDirs;
    pendingDirs.push_back(directory);
    bool isRoot = true;

    while (!pendingDirs.empty()) {
        fs::path currentDir = std::move(pendingDirs.back());
        pendingDirs.pop_back();

        error_code dirEc;
        fs::directory_iterator it(currentDir, dirEc);
        if (dirEc) {
            if (isRoot) {
                cerr << "Failed to open root directory: " << currentDir.u8string()
                     << " (" << dirEc.message() << ")\n";
                return files;
            }
            ++skippedEntries;
            cerr << "Warning: Skipping directory " << currentDir.u8string()
                 << " (" << dirEc.message() << ")\n";
            continue;
        }
        isRoot = false;

        const fs::directory_iterator end;
        while (it != end) {
            const fs::directory_entry& entry = *it;
            const fs::path entryPath = entry.path();

            bool collectRegularFile = false;
            bool followedLink = false;

#ifdef _WIN32
            const WindowsEntryInfo winInfo = inspectWindowsEntry(entryPath);
            if (!winInfo.ok) {
                ++skippedEntries;
                cerr << "Warning: Skipping entry " << entryPath.u8string()
                     << " (" << winInfo.error.message() << ")\n";
            } else if (winInfo.isDirectory) {
                if (winInfo.isReparsePoint) {
                    // Never traverse directory junctions (IO_REPARSE_TAG_MOUNT_POINT),
                    // directory symlinks (IO_REPARSE_TAG_SYMLINK), or other directory
                    // reparse points to prevent cycles.
                    if (winInfo.error) {
                        ++skippedEntries;
                        cerr << "Warning: Skipping reparse directory " << entryPath.u8string()
                             << " (" << winInfo.error.message() << ")\n";
                    }
                } else {
                    pendingDirs.push_back(entryPath);
                }
            } else if (winInfo.isReparsePoint) {
                if (winInfo.error) {
                    ++skippedEntries;
                    cerr << "Warning: Skipping reparse point " << entryPath.u8string()
                         << " (" << winInfo.error.message() << ")\n";
                } else if (winInfo.reparseTag == IO_REPARSE_TAG_SYMLINK) {
                    // Preserve original behavior of following symlinks to regular files.
                    followedLink = true;
                    error_code targetEc;
                    const fs::file_status targetStatus = fs::status(entryPath, targetEc);
                    if (targetEc) {
                        ++skippedEntries;
                        cerr << "Warning: Skipping symlink " << entryPath.u8string()
                             << " (" << targetEc.message() << ")\n";
                    } else if (fs::is_regular_file(targetStatus)) {
                        collectRegularFile = true;
                    }
                } else if (!IsReparseTagNameSurrogate(winInfo.reparseTag) && !winInfo.isDevice) {
                    // Non-surrogate reparse points (e.g., cloud/dedup tags) represent regular files.
                    collectRegularFile = true;
                }
            } else if (!winInfo.isDevice) {
                collectRegularFile = true;
            }
#else
            error_code statusEc;
            const fs::file_status linkStatus = entry.symlink_status(statusEc);
            if (statusEc) {
                ++skippedEntries;
                cerr << "Warning: Skipping entry " << entryPath.u8string()
                     << " (" << statusEc.message() << ")\n";
            } else if (fs::is_symlink(linkStatus)) {
                // Never traverse directory symlinks (avoids cycles), but follow
                // symlinks to regular files to preserve original scanner behavior.
                followedLink = true;
                error_code targetEc;
                const fs::file_status targetStatus = fs::status(entryPath, targetEc);
                if (targetEc) {
                    ++skippedEntries;
                    cerr << "Warning: Skipping symlink " << entryPath.u8string()
                         << " (" << targetEc.message() << ")\n";
                } else if (fs::is_regular_file(targetStatus)) {
                    collectRegularFile = true;
                }
            } else if (fs::is_directory(linkStatus)) {
                pendingDirs.push_back(entryPath);
            } else if (fs::is_regular_file(linkStatus)) {
                collectRegularFile = true;
            }
#endif

            if (collectRegularFile) {
                error_code sizeEc;
                const uintmax_t size = followedLink
                    ? fs::file_size(entryPath, sizeEc)
                    : entry.file_size(sizeEc);
                if (sizeEc) {
                    ++skippedEntries;
                    cerr << "Warning: Skipping file " << entryPath.u8string()
                         << " (" << sizeEc.message() << ")\n";
                } else {
                    FileInfo info;
                    info.path = entryPath;
                    info.size = size;
                    info.extension = toLowerAscii(entryPath.extension().u8string());

                    error_code timeEc;
                    const fs::file_time_type mtime = followedLink
                        ? fs::last_write_time(entryPath, timeEc)
                        : entry.last_write_time(timeEc);
                    if (!timeEc) {
                        info.lastModifiedUtc = formatFileTimeUtc(mtime, epochOffset);
                    }
                    files.push_back(std::move(info));
                }
            }

            error_code incEc;
            it.increment(incEc);
            if (incEc) {
                ++skippedEntries;
                cerr << "Warning: Error advancing directory " << currentDir.u8string()
                     << " (" << incEc.message() << ")\n";
                break;
            }
        }
    }

    success = true;
    return files;
}
