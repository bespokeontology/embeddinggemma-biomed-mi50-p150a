// SPDX-License-Identifier: Apache-2.0
// Pure C++17 Rule-0 GGUF Metadata & Tensor Inspector for google/embeddinggemma-biomed
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

enum GgufType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 30: return "BF16";
        default: return "OTHER";
    }
}

size_t ggml_elem_bytes(uint32_t t) {
    switch (t) {
        case 0: return 4;
        case 1: return 2;
        case 30: return 2;
        case 24: return 1;
        case 25: return 2;
        case 26: return 4;
        case 27: return 8;
        case 28: return 8;
        default: return 0;
    }
}

template <typename T>
bool read_val(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

bool read_str(std::ifstream& f, std::string& s) {
    uint64_t len = 0;
    if (!read_val(f, len)) return false;
    s.resize(len);
    if (len > 0 && !f.read(&s[0], static_cast<std::streamsize>(len))) return false;
    return true;
}

void skip_or_print_val(std::ifstream& f, uint32_t vtype, const std::string& key, bool print_val) {
    auto print_prefix = [&]() {
        if (print_val) std::cout << "  KV " << key << " = ";
    };
    switch (vtype) {
        case GGUF_TYPE_UINT8: { uint8_t v; read_val(f, v); if (print_val) { print_prefix(); std::cout << static_cast<unsigned>(v) << "\n"; } break; }
        case GGUF_TYPE_INT8:  { int8_t v;  read_val(f, v); if (print_val) { print_prefix(); std::cout << static_cast<int>(v) << "\n"; } break; }
        case GGUF_TYPE_UINT16:{ uint16_t v;read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_INT16: { int16_t v; read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_UINT32:{ uint32_t v;read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_INT32: { int32_t v; read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_FLOAT32:{ float v;  read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_BOOL:  { uint8_t v; read_val(f, v); if (print_val) { print_prefix(); std::cout << (v ? "true" : "false") << "\n"; } break; }
        case GGUF_TYPE_UINT64:{ uint64_t v;read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_INT64: { int64_t v; read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_FLOAT64:{ double v; read_val(f, v); if (print_val) { print_prefix(); std::cout << v << "\n"; } break; }
        case GGUF_TYPE_STRING: {
            std::string s;
            read_str(f, s);
            if (print_val) {
                print_prefix();
                if (s.size() > 200) std::cout << s.substr(0, 200) << "... (len=" << s.size() << ")\n";
                else std::cout << "\"" << s << "\"\n";
            }
            break;
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t etype = 0;
            uint64_t n = 0;
            read_val(f, etype);
            read_val(f, n);
            if (print_val) {
                print_prefix();
                std::cout << "[array etype=" << etype << " len=" << n << "]";
                if (n <= 32 && etype != GGUF_TYPE_ARRAY) std::cout << " {";
                else std::cout << "\n";
            }
            bool inline_print = print_val && (n <= 32) && (etype != GGUF_TYPE_ARRAY);
            for (uint64_t i = 0; i < n; ++i) {
                if (inline_print) {
                    if (i > 0) std::cout << ", ";
                    switch (etype) {
                        case GGUF_TYPE_UINT32: { uint32_t v; read_val(f, v); std::cout << v; break; }
                        case GGUF_TYPE_INT32:  { int32_t v;  read_val(f, v); std::cout << v; break; }
                        case GGUF_TYPE_FLOAT32:{ float v;    read_val(f, v); std::cout << v; break; }
                        case GGUF_TYPE_BOOL:   { uint8_t v;  read_val(f, v); std::cout << (v ? "true" : "false"); break; }
                        case GGUF_TYPE_STRING: { std::string s; read_str(f, s); std::cout << "\"" << s << "\""; break; }
                        default: skip_or_print_val(f, etype, "", false); break;
                    }
                } else {
                    skip_or_print_val(f, etype, "", false);
                }
            }
            if (inline_print) std::cout << "}\n";
            break;
        }
        default:
            std::cerr << "Unknown GGUF vtype " << vtype << " for key " << key << "\n";
            std::exit(2);
    }
}

void inspect_gguf(const std::string& path, bool list_all_tensors) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open " << path << "\n";
        std::exit(1);
    }
    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::cerr << "Not a GGUF file: " << path << "\n";
        std::exit(1);
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    read_val(f, version);
    read_val(f, n_tensors);
    read_val(f, n_kv);
    std::cout << "=== GGUF: " << path << " (v" << version << ", tensors=" << n_tensors << ", kv=" << n_kv << ") ===\n";
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        read_str(f, key);
        read_val(f, vtype);
        skip_or_print_val(f, vtype, key, true);
    }
    std::map<std::string, uint64_t> dtype_counts;
    std::map<std::string, uint64_t> prefix_params;
    uint64_t total_params = 0;
    uint64_t total_bytes = 0;
    std::cout << "--- TENSORS ---\n";
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t ndims = 0;
        read_str(f, name);
        read_val(f, ndims);
        std::vector<uint64_t> dims(ndims);
        uint64_t nelems = 1;
        for (uint32_t d = 0; d < ndims; ++d) {
            read_val(f, dims[d]);
            nelems *= dims[d];
        }
        uint32_t dtype = 0;
        uint64_t offset = 0;
        read_val(f, dtype);
        read_val(f, offset);
        const char* dt = ggml_type_name(dtype);
        dtype_counts[dt]++;
        total_params += nelems;
        total_bytes += nelems * ggml_elem_bytes(dtype);
        std::string pref = name.substr(0, name.find('.'));
        prefix_params[pref] += nelems;
        if (list_all_tensors || i < 40 || name.find("blk.0.") != std::string::npos ||
            name.find("blk.5.") != std::string::npos || name.find("blk.23.") != std::string::npos ||
            name.find("blk.") == std::string::npos) {
            std::cout << "  T[" << i << "] " << name << " [";
            for (uint32_t d = 0; d < ndims; ++d) {
                if (d > 0) std::cout << " x ";
                std::cout << dims[d];
            }
            std::cout << "] " << dt << " (" << dtype << ") off=" << offset << "\n";
        }
    }
    std::cout << "--- SUMMARY ---\n";
    std::cout << "  total_params=" << total_params << " (" << (static_cast<double>(total_params) / 1e6) << " M)\n";
    std::cout << "  total_bytes=" << total_bytes << " (" << (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) << " MiB)\n";
    for (const auto& kv : dtype_counts) {
        std::cout << "  dtype " << kv.first << ": " << kv.second << " tensors\n";
    }
    for (const auto& kv : prefix_params) {
        std::cout << "  prefix " << kv.first << ": " << kv.second << " params (" << (static_cast<double>(kv.second) / 1e6) << " M)\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: eg_inspect [--all] <file.gguf> [...]\n";
        return 1;
    }
    bool all = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--all") {
            all = true;
            continue;
        }
        inspect_gguf(arg, all);
    }
    return 0;
}
