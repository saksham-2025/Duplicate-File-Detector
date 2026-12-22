#include "json_writer.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>

using namespace std;
namespace fs = filesystem;

namespace {

const char* hashStatusToString(HashStatus status) {
    switch (status) {
        case HashStatus::Hashed:
            return "hashed";
        case HashStatus::SkippedUniqueSize:
            return "skipped_unique_size";
        case HashStatus::ReadError:
            return "error";
        case HashStatus::NotHashed:
        default:
            return "not_hashed";
    }
}

void writeQuotedString(ostream& out, const string& value) {
    out << '"' << escapeJsonString(value) << '"';
}

} // namespace

string escapeJsonString(const string& value) {
    string escaped;
    escaped.reserve(value.size());

    for (unsigned char ch : value) {
        switch (ch) {
            case '"':  escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\b': escaped += "\\b";  break;
            case '\f': escaped += "\\f";  break;
            case '\n': escaped += "\\n";  break;
            case '\r': escaped += "\\r";  break;
            case '\t': escaped += "\\t";  break;
            default:
                if (ch < 0x20) {
                    ostringstream oss;
                    oss << "\\u" << hex << setw(4) << setfill('0') << static_cast<int>(ch);
                    escaped += oss.str();
                } else {
                    escaped += static_cast<char>(ch);
                }
                break;
        }
    }

    return escaped;
}

bool writeJsonManifest(
    const fs::path& outputPath,
    const fs::path& rootDirectory,
    const vector<FileInfo>& files,
    const vector<DuplicateGroup>& duplicateGroups,
    const ScanStats& stats,
    double elapsedSeconds,
    bool hashDocsEnabled
) {
    ofstream out(outputPath, ios::binary | ios::trunc);
    if (!out) {
        cerr << "Failed to create JSON manifest: " << outputPath.u8string() << '\n';
        return false;
    }

    out.imbue(locale::classic());
    const double safeElapsed = isfinite(elapsedSeconds) ? elapsedSeconds : 0.0;

    out << "{\n";
    out << "  \"schema_version\": \"1.0\",\n";

    out << "  \"scan\": {\n";
    out << "    \"root_directory\": ";
    writeQuotedString(out, rootDirectory.u8string());
    out << ",\n";
    out << "    \"elapsed_seconds\": " << fixed << setprecision(6) << safeElapsed << ",\n";
    out << "    \"hash_mode\": ";
    writeQuotedString(out, hashDocsEnabled ? "candidates_and_docs" : "candidates_only");
    out << "\n  },\n";

    out << "  \"stats\": {\n";
    out << "    \"files_scanned\": " << stats.filesScanned << ",\n";
    out << "    \"candidate_files\": " << stats.candidateFiles << ",\n";
    out << "    \"duplicate_groups\": " << stats.duplicateGroups << ",\n";
    out << "    \"duplicate_files\": " << stats.duplicateFiles << ",\n";
    out << "    \"recoverable_bytes\": " << stats.recoverableBytes << ",\n";
    out << "    \"skipped_entries\": " << stats.skippedEntries << ",\n";
    out << "    \"hash_errors\": " << stats.hashErrors << "\n";
    out << "  },\n";

    out << "  \"files\": [";
    if (!files.empty()) {
        out << '\n';
        for (size_t i = 0; i < files.size(); ++i) {
            const FileInfo& file = files[i];
            out << "    {\n";
            out << "      \"path\": ";
            writeQuotedString(out, file.path.u8string());
            out << ",\n";
            out << "      \"size_bytes\": " << file.size << ",\n";
            out << "      \"extension\": ";
            writeQuotedString(out, file.extension);
            out << ",\n";
            out << "      \"last_modified_utc\": ";
            if (file.lastModifiedUtc.empty()) {
                out << "null";
            } else {
                writeQuotedString(out, file.lastModifiedUtc);
            }
            out << ",\n";
            out << "      \"sha256\": ";
            if (file.sha256.has_value()) {
                writeQuotedString(out, *file.sha256);
            } else {
                out << "null";
            }
            out << ",\n";
            out << "      \"hash_status\": ";
            writeQuotedString(out, hashStatusToString(file.hashStatus));
            out << ",\n";
            out << "      \"is_duplicate\": " << (file.duplicateGroupId.has_value() ? "true" : "false") << ",\n";
            out << "      \"duplicate_group_id\": ";
            if (file.duplicateGroupId.has_value()) {
                out << *file.duplicateGroupId;
            } else {
                out << "null";
            }
            out << "\n    }";
            if (i + 1 < files.size()) {
                out << ',';
            }
            out << '\n';
        }
        out << "  ";
    }
    out << "],\n";

    out << "  \"duplicate_groups\": [";
    if (!duplicateGroups.empty()) {
        out << '\n';
        for (size_t i = 0; i < duplicateGroups.size(); ++i) {
            const DuplicateGroup& group = duplicateGroups[i];
            out << "    {\n";
            out << "      \"group_id\": " << group.groupId << ",\n";
            out << "      \"sha256\": ";
            writeQuotedString(out, group.sha256);
            out << ",\n";
            out << "      \"size_bytes\": " << group.size << ",\n";
            out << "      \"recoverable_bytes\": " << group.recoverableBytes << ",\n";
            out << "      \"file_count\": " << group.paths.size() << ",\n";
            out << "      \"paths\": [";
            if (!group.paths.empty()) {
                out << '\n';
                for (size_t j = 0; j < group.paths.size(); ++j) {
                    out << "        ";
                    writeQuotedString(out, group.paths[j].u8string());
                    if (j + 1 < group.paths.size()) {
                        out << ',';
                    }
                    out << '\n';
                }
                out << "      ";
            }
            out << "]\n";
            out << "    }";
            if (i + 1 < duplicateGroups.size()) {
                out << ',';
            }
            out << '\n';
        }
        out << "  ";
    }
    out << "]\n";
    out << "}\n";

    out.close();
    if (!out) {
        cerr << "Failed to write JSON manifest: " << outputPath.u8string() << '\n';
        return false;
    }

    return true;
}
