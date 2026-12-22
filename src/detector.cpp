#include "detector.h"
#include "hasher.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <utility>

using namespace std;

namespace {

bool isSupportedDocument(const string& lowerExtension) {
    return lowerExtension == ".pdf"
        || lowerExtension == ".txt"
        || lowerExtension == ".docx";
}

} // namespace

vector<DuplicateGroup> detectDuplicates(
    vector<FileInfo>& files,
    ScanStats& stats,
    bool hashDocs
) {
    // Deterministic file order keeps output stable across runs and filesystems.
    sort(files.begin(), files.end(), [](const FileInfo& a, const FileInfo& b) {
        return a.path.u8string() < b.path.u8string();
    });

    stats.filesScanned = files.size();
    stats.candidateFiles = 0;
    stats.duplicateGroups = 0;
    stats.duplicateFiles = 0;
    stats.recoverableBytes = 0;
    stats.hashErrors = 0;

    // Stage 1: Group file indices by exact size
    unordered_map<uintmax_t, vector<size_t>> sizeGroups;
    for (size_t i = 0; i < files.size(); ++i) {
        files[i].sha256.reset();
        files[i].duplicateGroupId.reset();
        files[i].hashStatus = HashStatus::NotHashed;
        sizeGroups[files[i].size].push_back(i);
    }

    struct PendingGroup {
        DuplicateGroup group;
        vector<size_t> memberIndices;
    };
    vector<PendingGroup> pendingGroups;

    // Stage 2: Hash same-size candidates (and optionally unique-size documents)
    for (const auto& [size, indices] : sizeGroups) {
        if (indices.size() < 2) {
            FileInfo& file = files[indices[0]];
            if (hashDocs && isSupportedDocument(file.extension)) {
                string hash = calculateHash(file.path);
                if (hash.empty()) {
                    file.hashStatus = HashStatus::ReadError;
                    ++stats.hashErrors;
                } else {
                    file.sha256 = std::move(hash);
                    file.hashStatus = HashStatus::Hashed;
                }
            } else {
                file.hashStatus = HashStatus::SkippedUniqueSize;
            }
            continue;
        }

        stats.candidateFiles += indices.size();
        unordered_map<string, vector<size_t>> hashGroups;

        for (size_t idx : indices) {
            FileInfo& file = files[idx];
            string hash = calculateHash(file.path);
            if (hash.empty()) {
                file.hashStatus = HashStatus::ReadError;
                ++stats.hashErrors;
                continue;
            }
            file.sha256 = hash;
            file.hashStatus = HashStatus::Hashed;
            hashGroups[hash].push_back(idx);
        }

        // Identify exact duplicate groups
        for (auto& [hash, dupIndices] : hashGroups) {
            if (dupIndices.size() > 1) {
                sort(dupIndices.begin(), dupIndices.end(), [&files](size_t a, size_t b) {
                    return files[a].path.u8string() < files[b].path.u8string();
                });

                DuplicateGroup group;
                group.sha256 = hash;
                group.size = size;
                group.recoverableBytes = static_cast<uintmax_t>(dupIndices.size() - 1) * size;
                group.paths.reserve(dupIndices.size());
                for (size_t idx : dupIndices) {
                    group.paths.push_back(files[idx].path);
                }

                stats.duplicateGroups++;
                stats.duplicateFiles += dupIndices.size();
                stats.recoverableBytes += group.recoverableBytes;

                pendingGroups.push_back(PendingGroup{std::move(group), std::move(dupIndices)});
            }
        }
    }

    // Sort duplicate groups deterministically and assign 1-based group IDs
    sort(pendingGroups.begin(), pendingGroups.end(), [](const PendingGroup& a, const PendingGroup& b) {
        const string firstA = a.group.paths.front().u8string();
        const string firstB = b.group.paths.front().u8string();
        if (firstA != firstB) {
            return firstA < firstB;
        }
        return a.group.sha256 < b.group.sha256;
    });

    vector<DuplicateGroup> duplicates;
    duplicates.reserve(pendingGroups.size());

    for (size_t i = 0; i < pendingGroups.size(); ++i) {
        const size_t groupId = i + 1;
        pendingGroups[i].group.groupId = groupId;
        for (size_t idx : pendingGroups[i].memberIndices) {
            files[idx].duplicateGroupId = groupId;
        }
        duplicates.push_back(std::move(pendingGroups[i].group));
    }

    return duplicates;
}
