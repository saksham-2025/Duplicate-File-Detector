#include "hasher.h"
#include<fstream>
#include<iostream>
#include <openssl/evp.h>
using namespace std ;
std::string calculateHash( const std::filesystem::path &filePath){

ifstream file (filePath , ios::binary);

    if (!file){
        cout << "Failed to open file \n";
        return "";
    }
       // Create SHA-256 context
    EVP_MD_CTX* context = EVP_MD_CTX_new();

    if (context == nullptr){
        cout << "Failed to create hash context\n";
        return "";
    }

    // Initialize SHA-256
    if (EVP_DigestInit_ex(context, EVP_sha256(), nullptr) != 1){
        cout << "Failed to initialize SHA-256\n";
        EVP_MD_CTX_free(context);
        return "";
    }
    char buffer[1024];

    while (true){
        file.read(buffer, sizeof(buffer));
        streamsize bytesRead = file.gcount();
        if (bytesRead == 0)  break;

          // Add current chunk to SHA-256
        if (EVP_DigestUpdate(context, buffer, bytesRead) != 1)
        {
            cout << "Failed to update SHA-256\n";
            EVP_MD_CTX_free(context);
            return "";
        }

        if (file.eof())   break;
    }


   // Final SHA-256 digest
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hashLength = 0;

    if (EVP_DigestFinal_ex(context, hash, &hashLength) != 1)
    {
        cout << "Failed to finalize SHA-256\n";
        EVP_MD_CTX_free(context);
        return "";
    }

    // Context no longer needed
    EVP_MD_CTX_free(context);

    // Convert raw bytes to hexadecimal string
    stringstream result;

    for (unsigned int i = 0; i < hashLength; i++)
    {
        result << hex
               << setw(2)
               << setfill('0')
               << static_cast<int>(hash[i]);
    }
return result.str();
}
