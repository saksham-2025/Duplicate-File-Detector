#include "hasher.h"

#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>
#include <openssl/evp.h>

using namespace std;

namespace {

constexpr size_t kHashBufferSize = 64 * 1024; // 64 KB chunk buffer

struct EvpMdCtxDeleter {
    void operator()(EVP_MD_CTX* ctx) const noexcept {
        EVP_MD_CTX_free(ctx);
    }
};

using EvpMdCtxPtr = unique_ptr<EVP_MD_CTX, EvpMdCtxDeleter>;

} // namespace

std::string calculateHash(const std::filesystem::path& filePath) {
    ifstream file(filePath, ios::binary);
    if (!file) {
        cerr << "Failed to open file: " << filePath.u8string() << '\n';
        return "";
    }

    // Create SHA-256 context with RAII cleanup
    EvpMdCtxPtr context(EVP_MD_CTX_new());
    if (!context) {
        cerr << "Failed to create hash context for: " << filePath.u8string() << '\n';
        return "";
    }

    // Initialize SHA-256
    if (EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1) {
        cerr << "Failed to initialize SHA-256 for: " << filePath.u8string() << '\n';
        return "";
    }

    vector<char> buffer(kHashBufferSize);
    while (true) {
        file.read(buffer.data(), static_cast<streamsize>(buffer.size()));
        const streamsize bytesRead = file.gcount();

        if (bytesRead > 0) {
            if (EVP_DigestUpdate(context.get(), buffer.data(), static_cast<size_t>(bytesRead)) != 1) {
                cerr << "Failed to update SHA-256 for: " << filePath.u8string() << '\n';
                return "";
            }
        }

        if (file.bad()) {
            cerr << "Failed to read file: " << filePath.u8string() << '\n';
            return "";
        }

        if (bytesRead == 0 || file.eof()) {
            break;
        }
    }

    // Final SHA-256 digest
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hashLength = 0;

    if (EVP_DigestFinal_ex(context.get(), hash, &hashLength) != 1) {
        cerr << "Failed to finalize SHA-256 for: " << filePath.u8string() << '\n';
        return "";
    }

    // Convert raw bytes to hexadecimal string
    ostringstream result;
    for (unsigned int i = 0; i < hashLength; i++) {
        result << hex << setw(2) << setfill('0') << static_cast<int>(hash[i]);
    }
    return result.str();
}
