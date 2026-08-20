#include "scanner.h"
#include <iostream>

using namespace std ;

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

    