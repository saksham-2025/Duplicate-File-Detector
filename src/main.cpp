#include <iostream>
#include <filesystem>
#include <vector>
#include <unordered_map>
#include <fstream>
#include "fileinfo.h"
#include "hasher.h"
using namespace std;
namespace fs = filesystem;

vector <FileInfo> scanDirectory (const fs::path& directory){
    vector <FileInfo> files ;
    if (!fs::exists(directory)){
    cout << "Path does not exist.\n";
    return files;
    }

    if (!fs::is_directory(directory)){
    cout << "Path is not a directory.\n";
    return files ;
    }
    
    for (const auto& entry : fs::recursive_directory_iterator(directory)){
        if (entry.is_regular_file()){
            FileInfo f ;
            f.path = entry.path();
            f.size = entry.file_size();    
            files.push_back(f);
        }
    }
    return files;
}

    

int main() {
    
  string inputPath;
  cout << "Enter directory path: ";
  getline(cin, inputPath);
  
  vector <FileInfo> files = scanDirectory(inputPath);
 
// For Grouping according to the Size 
  unordered_map <uintmax_t , vector <FileInfo>> groups ;
    for (const auto& file : files){
        groups[file.size].push_back(file);
    }

// now if size>1 means then now calulate hash acc to each groups and put 
// same hash files in same vector 
unordered_map<string , vector <FileInfo>> hashGroups ;
    for (const auto& [size , group] : groups){
        if (group.size()<2) continue ;

        for (const auto& file :group){
            string hash =calculateHash(file.path);

            hashGroups[hash].push_back(file);
        }
    }
// just finding the actual duplicates 
for (const auto& [hash, duplicateGroup] : hashGroups)
{
    if (duplicateGroup.size() > 1)
    {
        cout << "\nDuplicate Group:\n";

        for (const auto& file : duplicateGroup)
        {
            cout << "    " << file.path << '\n';
        }
    }
}

    
//    string hash = calculateHash("F:\\Test Folder\\img 4.png");
//     cout << "SHA-256: " << hash << '\n';
return 0;
}