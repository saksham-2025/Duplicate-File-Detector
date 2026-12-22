#include "reporter.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace std;
namespace fs = filesystem;

string formatBytes(uintmax_t bytes){
    const double KB = 1024.0;
    const double MB = KB * 1024.0;
    const double GB = MB * 1024.0;

    stringstream ss;
    ss << fixed << setprecision(2);

    if (bytes < KB)
        ss << bytes << " B";
    else if (bytes < MB)
        ss << bytes / KB << " KB";
    else if (bytes < GB)
        ss << bytes / MB << " MB";
    else
        ss << bytes / GB << " GB";

    return ss.str();
}

bool generateReport(const vector<DuplicateGroup>& duplicates, const ScanStats& stats, const fs::path& outputPath){

    ofstream report(outputPath);

    if (!report){
        cerr << "Failed to create report: " << outputPath.u8string() << '\n';
        return false;
    }

    report << "========================================\n";
    report << "             DUPDETECT REPORT\n";
    report << "========================================\n\n";
    report << "Files scanned      : "<< stats.filesScanned << '\n';
    report << "Candidate files    : "<< stats.candidateFiles << '\n';
    report << "Duplicate groups   : "<< stats.duplicateGroups << '\n';
    report << "Duplicate files    : "<< stats.duplicateFiles << '\n';
    report << "Recoverable space  : "<< formatBytes(stats.recoverableBytes) << "\n";
    report << "\n----------------------------------------\n";
    report << "           DUPLICATE GROUPS\n";
    report << "----------------------------------------\n";

    int groupNumber = 1;

    for (const auto& group : duplicates){
        report << "\n[Group " << groupNumber++ << "]\n";
        report << "Size : "<< static_cast<double>(group.size) / 1024 << " KB\n";
        report << "Files:\n";

        int fileNumber = 1;

        for (const auto& filePath : group.paths){
            report << "  "<< fileNumber++<< ". "<< filePath << '\n';
        }
    }

    report << "\n========================================\n";
    report.close();

    if (!report){
        cerr << "Failed to write report: " << outputPath.u8string() << '\n';
        return false;
    }

    return true;
}
