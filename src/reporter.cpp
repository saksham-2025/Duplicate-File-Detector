#include "reporter.h"

#include <fstream>
#include <iostream>

using namespace std;
namespace fs = filesystem;

void generateReport(
    const vector<vector<FileInfo>>& duplicates,
    const ScanStats& stats,
    const fs::path& outputPath)
{

    ofstream report(outputPath);

    if (!report){
        cout << "Failed to create report.\n";
        return;
    }

    report << "========================================\n";
    report << "             DUPDETECT REPORT\n";
    report << "========================================\n\n";
    report << "Files scanned      : "<< stats.filesScanned << '\n';
    report << "Candidate files    : "<< stats.candidateFiles << '\n';
    report << "Duplicate groups   : "<< stats.duplicateGroups << '\n';
    report << "Duplicate files    : "<< stats.duplicateFiles << '\n';
    report << "Recoverable space  : "<< static_cast<double>(stats.recoverableBytes) / (1024 * 1024) << " MB\n";


report << "\n----------------------------------------\n";
report << "           DUPLICATE GROUPS\n";
report << "----------------------------------------\n";

int groupNumber = 1;

for (const auto& group : duplicates)
{
    report << "\n[Group " << groupNumber++ << "]\n";

    report << "Size : "
           << static_cast<double>(group[0].size) / 1024
           << " KB\n";

    report << "Files:\n";

    int fileNumber = 1;

    for (const auto& file : group)
    {
        report << "  "
               << fileNumber++
               << ". "
               << file.path
               << '\n';
    }
}

report << "\n========================================\n";
report.close();


}

string formatBytes(uintmax_t bytes)
{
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