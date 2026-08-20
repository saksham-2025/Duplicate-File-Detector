#include "scanner.h"
#include <iostream>

using namespace std ;

namespace fs = filesystem;


vector <FileInfo> scanDirectory (const fs::path& directory, bool &success){
    vector <FileInfo> files ;
    if (!fs::exists(directory)){
    cout << "\033[1m" << "          PATH DOES NOT EXIST" << "\033[0m\n";
    return files;
    }

    if (!fs::is_directory(directory)){
    cout << "\033[1m" << "          PATH IS NOT A DIRECTORY" << "\033[0m\n";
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
    success =true;
    return files;
}

    