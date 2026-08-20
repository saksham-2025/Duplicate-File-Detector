#include <iostream>
#include <filesystem>
#include <vector>
#include "fileinfo.h"
#include "scanner.h"
#include "detector.h"
#include<chrono>
using namespace std;
namespace fs = filesystem;


int main() {
    
  bool success =false ;
  string inputPath;
  cout << "Enter directory path: ";
  getline(cin, inputPath);
  auto start = chrono::steady_clock::now();
  cout << "\n========================================\n";
  cout << "             DUPDETECT\n";
  cout << "========================================\n";
  
  cout << "\nScanning: " << inputPath << "\n\n";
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
        << static_cast<double>(stats.recoverableBytes) / (1024 * 1024)<< " MB\n";

    cout << "Scan time          : "<< elapsed.count() << " s\n";
    
    cout << "\n----------------------------------------\n";
    cout << "           DUPLICATE GROUPS\n";
    cout << "----------------------------------------\n";

    int groupNumber = 1;

    for (const auto& group : duplicates){
        cout << "\n[Group " << groupNumber++ << "]\n";
        cout << "Size : "<< static_cast<double>(group[0].size) / 1024<< " KB\n";
        cout << "Files:\n";

        int fileNumber = 1;

        for (const auto& file : group){
            cout << "  " << fileNumber++ << ". "
                << file.path << '\n';
        }
    }


return 0;
}