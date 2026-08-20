#include <iostream>
#include <filesystem>
#include <vector>
#include <unordered_map>
#include <fstream>
#include "fileinfo.h"
#include "hasher.h"
#include "scanner.h"
#include "detector.h"
using namespace std;
namespace fs = filesystem;


int main() {
    
  string inputPath;
  cout << "Enter directory path: ";
  getline(cin, inputPath);
  
  vector <FileInfo> files = scanDirectory(inputPath);
 
  vector<vector<FileInfo>> duplicates = findDuplicates(files);
      
    for (const auto& group : duplicates){
        cout << "\nDuplicate Group:\n";

        for (const auto& file : group){
            cout << "    " << file.path << '\n';
        }
    }


return 0;
}