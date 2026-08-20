#include "detector.h"
#include "hasher.h"

#include <unordered_map>
#include <string>

using namespace std;

vector<vector<FileInfo>> findDuplicates(const vector<FileInfo>& files,ScanStats &stats){
    vector<vector<FileInfo>> duplicates;
    unordered_map<uintmax_t, vector<FileInfo>> groups;
    // Group by size
    stats.filesScanned =files.size();
    for (const auto& file : files){
        groups[file.size].push_back(file);
    }

    // Hash same-size candidates
    for (const auto& [size, group] : groups){
        if (group.size() < 2)
            continue;
        stats.candidateFiles += group.size();
        unordered_map<string, vector<FileInfo>> hashGroups;
        for (const auto& file : group){
            string hash = calculateHash(file.path);
            if(hash.empty()) continue ;
            hashGroups[hash].push_back(file);
        }

        // Find actual duplicate groups
        for (const auto& [hash, duplicateGroup] : hashGroups){
            if (duplicateGroup.size() > 1){
                duplicates.push_back(duplicateGroup);
                stats.duplicateGroups++;
                stats.duplicateFiles+=duplicateGroup.size();
                stats.recoverableBytes +=(duplicateGroup.size()-1)*duplicateGroup[0].size;
            }
        }
    }
    return duplicates;
}