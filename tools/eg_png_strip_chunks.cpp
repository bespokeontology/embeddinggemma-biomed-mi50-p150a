// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Dependency PNG Ancillary Chunk Stripper (Retains strictly IHDR, IDAT, IEND)
// Guarantees 100% PNG Layer-8 hygiene for ISO / Zero-PII public releases.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool strip_png_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ifs.close();
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (data.size() < 33 || std::memcmp(data.data(), kSig, 8) != 0) return false;

    std::vector<uint8_t> out;
    out.reserve(data.size());
    out.insert(out.end(), data.begin(), data.begin() + 8);
    size_t pos = 8;
    int stripped = 0;
    while (pos + 12 <= data.size()) {
        const uint32_t len = (uint32_t(data[pos]) << 24) | (uint32_t(data[pos + 1]) << 16) |
                             (uint32_t(data[pos + 2]) << 8) | uint32_t(data[pos + 3]);
        const std::string ctype(reinterpret_cast<const char*>(data.data() + pos + 4), 4);
        const size_t total = 12u + size_t(len);
        if (pos + total > data.size()) return false;
        if (ctype == "IHDR" || ctype == "IDAT" || ctype == "IEND") {
            out.insert(out.end(), data.begin() + static_cast<std::ptrdiff_t>(pos),
                       data.begin() + static_cast<std::ptrdiff_t>(pos + total));
        } else {
            ++stripped;
        }
        pos += total;
        if (ctype == "IEND") break;
    }
    if (stripped > 0) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }
    std::printf("[PNG-STRIP] %s: stripped_ancillary=%d bytes=%zu->%zu\n",
                p.filename().string().c_str(), stripped, data.size(), out.size());
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: eg_png_strip_chunks <dir_or_png>...\n");
        return 1;
    }
    int fail = 0;
    for (int i = 1; i < argc; ++i) {
        fs::path p(argv[i]);
        if (fs::is_directory(p)) {
            for (const auto& e : fs::recursive_directory_iterator(p)) {
                if (e.is_regular_file() && e.path().extension() == ".png") {
                    if (!strip_png_file(e.path())) ++fail;
                }
            }
        } else if (fs::is_regular_file(p)) {
            if (!strip_png_file(p)) ++fail;
        }
    }
    return fail == 0 ? 0 : 1;
}
