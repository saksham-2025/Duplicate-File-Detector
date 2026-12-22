#include <chrono>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "detector.h"
#include "fileinfo.h"
#include "json_writer.h"
#include "reporter.h"
#include "scanner.h"

using namespace std;
namespace fs = filesystem;

namespace {

string trimAndUnquote(string value) {
    const string whitespace = " \t\r\n";
    const size_t start = value.find_first_not_of(whitespace);
    if (start == string::npos) {
        return "";
    }
    const size_t end = value.find_last_not_of(whitespace);
    value = value.substr(start, end - start + 1);

    if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
        value = value.substr(1, value.size() - 2);
    }
    return value;
}

void printUsage(const char* programName) {
    cout << "Usage: " << programName << " [options]\n"
         << "Options:\n"
         << "  --dir <path>      Directory to scan (non-interactive mode)\n"
         << "  --report <path>   Text report output path (default: duplicate_report.txt)\n"
         << "  --json <path>     Write structured JSON manifest to <path>\n"
         << "  --hash-docs       Also hash unique-size .pdf, .txt, and .docx files\n"
         << "  -h, --help        Show this help message\n";
}

struct CliOptions {
    bool hasDir = false;
    string inputPath;
    fs::path reportPath = "duplicate_report.txt";
    optional<fs::path> jsonPath;
    bool hashDocs = false;
    bool showHelp = false;
};

bool parseArgs(int argc, char* argv[], CliOptions& options) {
    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            options.showHelp = true;
            return true;
        } else if (arg == "--hash-docs") {
            options.hashDocs = true;
        } else if (arg == "--dir") {
            if (i + 1 >= argc) {
                cerr << "Error: --dir requires a path argument.\n";
                return false;
            }
            options.inputPath = trimAndUnquote(argv[++i]);
            if (options.inputPath.empty()) {
                cerr << "Error: --dir path cannot be empty.\n";
                return false;
            }
            options.hasDir = true;
        } else if (arg == "--report") {
            if (i + 1 >= argc) {
                cerr << "Error: --report requires a file path argument.\n";
                return false;
            }
            const string pathArg = trimAndUnquote(argv[++i]);
            if (pathArg.empty()) {
                cerr << "Error: --report path cannot be empty.\n";
                return false;
            }
            options.reportPath = pathArg;
        } else if (arg == "--json") {
            if (i + 1 >= argc) {
                cerr << "Error: --json requires a file path argument.\n";
                return false;
            }
            const string pathArg = trimAndUnquote(argv[++i]);
            if (pathArg.empty()) {
                cerr << "Error: --json path cannot be empty.\n";
                return false;
            }
            options.jsonPath = fs::path(pathArg);
        } else {
            cerr << "Error: Unknown argument: " << arg << '\n';
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    CliOptions options;
    if (!parseArgs(argc, argv, options)) {
        printUsage(argc > 0 ? argv[0] : "DupDetect");
        return 2;
    }

    if (options.showHelp) {
        printUsage(argc > 0 ? argv[0] : "DupDetect");
        return 0;
    }

    if (!options.hasDir) {
        cout << "Enter directory path: ";
        if (!getline(cin, options.inputPath)) {
            cerr << "Error: Failed to read directory path from input.\n";
            return 1;
        }
        options.inputPath = trimAndUnquote(options.inputPath);
    }

    cout << "\n========================================\n";
    cout << "             DUPDETECT\n";
    cout << "========================================\n";
    cout << "\nScanning: " << options.inputPath << "\n\n";

    bool success = false;
    size_t skippedEntries = 0;
    const auto start = chrono::steady_clock::now();
    vector<FileInfo> files = scanDirectory(options.inputPath, success, skippedEntries);
    if (!success) {
        return 1;
    }

    ScanStats stats;
    stats.skippedEntries = skippedEntries;
    vector<DuplicateGroup> duplicates = detectDuplicates(files, stats, options.hashDocs);
    const auto end = chrono::steady_clock::now();
    const chrono::duration<double> elapsed = end - start;

    cout << "Files scanned      : " << stats.filesScanned << '\n';
    cout << "Candidate files    : " << stats.candidateFiles << '\n';
    cout << "Duplicate groups   : " << stats.duplicateGroups << '\n';
    cout << "Duplicate files    : " << stats.duplicateFiles << '\n';
    cout << "Recoverable space  : " << formatBytes(stats.recoverableBytes) << '\n';

    const bool reportOk = generateReport(duplicates, stats, options.reportPath);
    bool jsonOk = true;
    if (options.jsonPath.has_value()) {
        jsonOk = writeJsonManifest(
            *options.jsonPath,
            options.inputPath,
            files,
            duplicates,
            stats,
            elapsed.count(),
            options.hashDocs
        );
    }

    cout << "Scan time          : " << elapsed.count() << " s\n";
    cout << "Detailed Report    : " << options.reportPath.u8string() << '\n';
    if (options.jsonPath.has_value()) {
        cout << "JSON Manifest      : " << options.jsonPath->u8string() << '\n';
    }

    return (reportOk && jsonOk) ? 0 : 1;
}
