#include <iostream>
#include <filesystem>

using namespace std;
namespace fs = filesystem;
int main() {

    // fs::path p("F:/Projects/Duplicate-File-Detector/src/main.cpp");

    // cout << "Path        : " << p << '\n';
    // cout << "Filename    : " << p.filename() << '\n';
    // cout << "Stem        : " << p.stem() << '\n';
    // cout << "Extension   : " << p.extension() << '\n';
    // cout << "Parent Path : " << p.parent_path() << '\n';
    
    for (const auto& entry : fs::recursive_directory_iterator("F:/Test Folder"))
    {
        if(entry.is_regular_file()){
            cout << entry.path() << '\n';
        }
    }
    return 0;
}