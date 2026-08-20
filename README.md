# 🚀 DupDetect

A C++17 command-line duplicate file detector that recursively scans directories, filters potential duplicates using file size, and verifies file content using SHA-256 hashing.

## 📖 Overview

DupDetect is a command-line utility designed to identify duplicate files within a directory and its subdirectories.

The application uses a two-stage detection approach. Files are first grouped by size to eliminate files that cannot be duplicates. SHA-256 hashing is then performed only on files with matching sizes to verify
identical content.

DupDetect also provides scan statistics, recoverable storage calculation, execution time measurement, and a detailed report containingthe detected duplicate groups and their file paths.

## 🌟 Project Highlights

- Two-stage duplicate detection using file size and SHA-256.
- Chunk-based hashing for memory-efficient file processing.
- Recoverable storage analysis for duplicate files.
- Detailed reports for large duplicate scan results.
- Modular C++ architecture with CMake build support.

## ✨ Features

### 🔍 Duplicate Detection
- Recursive directory scanning
- File-size based candidate filtering
- SHA-256 content verification
- Duplicate grouping

### 📊 Scan Analysis
- Files scanned and candidate count
- Duplicate groups and duplicate file count
- Recoverable storage calculation
- Scan execution time

### 📄 Reporting
- Human-readable storage formatting
- Detailed duplicate report with file paths
- Clean terminal summary for large scan results

## 🔍 How DupDetect Works

DupDetect uses a two-stage approach to reduce unnecessary file hashing.

```text
Directory
    ↓
Recursive File Scan
    ↓
Group Files by Size
    ↓
Discard Unique Sizes
    ↓
SHA-256 Hashing
    ↓
Group Files by Hash
    ↓
Duplicate Groups
    ↓
Statistics + Report
```

## 🏗️ Architecture

DupDetect follows a modular architecture where each component is responsible
for a specific part of the duplicate detection process.

```text
                         +----------------+
                         |    main.cpp    |
                         +-------+--------+
                                 |
                         Application Flow
                                 |
          +----------------------+----------------------+
          |                      |                      |
          v                      v                      v
   +-------------+        +-------------+        +-------------+
   |   Scanner   |        |  Detector   |        |  Reporter   |
   +------+------+        +------+------+        +-------------+
          |                      |
          v                      v
   File Metadata              Hasher
                                 |
                                 v
                         OpenSSL EVP / SHA-256
```
### Modules

- **scanner.cpp** – Recursively scans directories and collects file paths and sizes.
- **hasher.cpp** – Reads candidate files in chunks and calculates SHA-256 hashes using OpenSSL EVP.
- **detector.cpp** – Groups files by size, hashes candidates, identifies duplicate groups, and calculates statistics.
- **reporter.cpp** – Generates the detailed duplicate report and formats storage sizes.
- **main.cpp** – Handles user input, coordinates the detection pipeline, displays scan statistics, and measures execution time.
## 📂 Project Structure

```text
Duplicate-File-Detector/
├── include/                  # Header files
│   ├── detector.h
│   ├── fileinfo.h
│   ├── hasher.h
│   ├── reporter.h
│   ├── scanner.h
│   └── stats.h
│
├── src/                      # Source files
│   ├── detector.cpp
│   ├── hasher.cpp
│   ├── main.cpp
│   ├── reporter.cpp
│   └── scanner.cpp
│
├── CMakeLists.txt            # CMake build configuration
├── .gitignore
└── README.md                 # Project documentation
```

## 🛠️ Technologies Used

- **Language:** C++17
- **Hashing:** SHA-256
- **Cryptographic Library:** OpenSSL EVP
- **Filesystem:** `std::filesystem`
- **Standard Library:** STL (`vector`, `unordered_map`, `string`)
- **Build System:** CMake

## ⚙️ Build & Run

### Prerequisites

- C++17 compatible compiler
- CMake
- OpenSSL

### Build

Configure the project using CMake:

```powershell
cmake -S . -B build
```
Build the project:

```powershell
cmake --build build
```
Run:
```powershell
.\build\DupDetect.exe
```
The program will prompt for the directory to scan:
```
Enter directory path: F:\Test Folder
```

## 📊 Example Output

Example scan performed on a large directory containing over 10,000 files:

```text
========================================
             DUPDETECT
========================================

Scanning: E:\Assignments

Files scanned      : 10198
Candidate files    : 5731
Duplicate groups   : 827
Duplicate files    : 2323
Recoverable space  : 16.75 MB
Scan time          : 1.51 s
Detailed Report    : duplicate_report.txt
```

## 📄 Duplicate Report

For large scan results, DupDetect generates a detailed report:

```text
duplicate_report.txt
```
The report contains:
- Scan statistics
- Duplicate group numbers
- File size for each duplicate group
- File paths belonging to each group

```
========================================
             DUPDETECT REPORT
========================================

Files scanned      : 10198
Candidate files    : 5731
Duplicate groups   : 827
Duplicate files    : 2323
Recoverable space  : 16.75 MB

----------------------------------------
           DUPLICATE GROUPS
----------------------------------------

[Group 1]
Size : 125.50 KB
Files:
  1. E:\Assignments\file1.pdf
  2. E:\Assignments\Backup\file1.pdf
  ```

  ## ⚡ Performance & Complexity

Let:

- `N` = total number of files
- `B` = total number of bytes processed during hashing

### Time Complexity

- **Directory scanning:** `O(N)`
- **Size-based grouping:** `O(N)` average with `unordered_map`
- **SHA-256 hashing:** `O(B)`
- **Overall:** `O(N + B)`

The size-based filtering stage reduces `B` by avoiding SHA-256 hashing for
files with unique sizes.

### Space Complexity

The application stores file metadata and duplicate groups in memory:

```text
O(N)
```
## 🚧 Limitations

- Does not automatically delete duplicate files.
- Filesystem permission and inaccessible-directory handling can be improved.

## 🚀 Future Improvements

- Parallel file hashing for faster processing of large datasets.
- Command-line arguments for directory and report paths.
- Progress indicator for large directory scans.
- Support for JSON/CSV report generation.

## 📚 Learning Outcomes

Through this project, I gained hands-on experience with:

- C++17 filesystem programming using `std::filesystem`
- File hashing and SHA-256 content verification
- Chunk-based file processing
- STL containers and hash-based grouping
- Modular C++ project design
- Performance measurement using `std::chrono`
- CMake-based project configuration
- Designing a multi-stage filtering algorithm
