#include "hasher.h"
#include<fstream>
#include<iostream>
#include <openssl/sha.h>
using namespace std ;
std::string calculateHash( const std::filesystem::path &filePath){

ifstream file (filePath , ios::binary);

    if (!file){
        cout << "Failed to open file \n";
        return "";
    }
    SHA256_CTX sha256;
    SHA256_Init(&sha256);
    char buffer[1024];

    while (true){
        file.read(buffer, sizeof(buffer));
        streamsize bytesRead = file.gcount();
        if (bytesRead == 0)  break;

        SHA256_Update(&sha256, buffer, bytesRead);

        if (file.eof())   break;
    }
unsigned char hash[SHA256_DIGEST_LENGTH];

SHA256_Final(hash, &sha256);
stringstream result ;

    for (int i = 0; i < SHA256_DIGEST_LENGTH; i++)
    {
        result << hex
            << setw(2)
            << setfill('0')
            << static_cast<int>(hash[i]);
    }
return result.str();
}
