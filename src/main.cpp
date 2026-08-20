#include <iostream>
#include <filesystem>
#include <vector>
#include "fileinfo.h"
#include "scanner.h"
#include "detector.h"
#include "reporter.h"
#include<chrono>
using namespace std;
namespace fs = filesystem;


int main() {
    
  bool success =false ;
  string inputPath;
  cout << "Enter directory path: ";
  getline(cin, inputPath);
  cout << "\n========================================\n";
  cout << "             DUPDETECT\n";
  cout << "========================================\n";
  
  cout << "\nScanning: " << inputPath << "\n\n";
  auto start = chrono::steady_clock::now();
  vector <FileInfo> files = scanDirectory(inputPath,success);
  if (!success) return 0;
  

  ScanStats stats ;
  vector<vector<FileInfo>> duplicates = findDuplicates(files,stats);
  auto end = chrono::steady_clock::now();
  chrono::duration<double> elapsed = end - start;

    cout << "Files scanned      : "<< stats.filesScanned << '\n';
    cout << "Candidate files    : "<< stats.candidateFiles << '\n';
    cout << "Duplicate groups   : "<< stats.duplicateGroups << '\n';
    cout << "Duplicate files    : "<< stats.duplicateFiles << '\n';
    cout << "Recoverable space  : "
        << formatBytes(stats.recoverableBytes) << "\n";
    generateReport(duplicates,stats,"duplicate_report.txt");
    cout << "Scan time          : "<< elapsed.count() << " s\n";
    cout << "Detailed Report    : "<< "duplicate_report.txt";

return 0;
}