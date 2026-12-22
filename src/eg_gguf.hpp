// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Dependency Memory-Mapped GGUF v3 Reader for google/embeddinggemma-biomed
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace eg {

enum GgufValType : uint32_t {
    GGUF_UINT8   = 0,
    GGUF_INT8    = 1,
    GGUF_UINT16  = 2,
    GGUF_INT16   = 3,
    GGUF_UINT32  = 4,
    GGUF_INT32   = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL    = 7,
    GGUF_STRING  = 8,
    GGUF_ARRAY   = 9,
    GGUF_UINT64  = 10,
    GGUF_INT64   = 11,
    GGUF_FLOAT64 = 12,
};

enum GgmlType : uint32_t {
    GGML_F32  = 0,
    GGML_F16  = 1,
    GGML_BF16 = 30,
};

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

struct GgufTensor {
    std::string name;
    uint32_t ndims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t dtype = 0;
    uint64_t offset = 0;
    const uint8_t* data = nullptr;

    uint64_t nelems() const noexcept {
        uint64_t n = 1;
        for (uint32_t i = 0; i < ndims; ++i) n *= ne[i];
        return n;
    }

    // Widens BF16 or copies F32 into an FP32 vector (zero FP16 anywhere).
    std::vector<float> to_f32() const {
        const uint64_t n = nelems();
        std::vector<float> out(n);
        if (dtype == GGML_F32) {
            std::memcpy(out.data(), data, n * sizeof(float));
        } else if (dtype == GGML_BF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(data);
            for (uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
        } else {
            throw std::runtime_error("Unsupported GGML dtype " + std::to_string(dtype) + " for " + name);
        }
        return out;
    }

    const uint16_t* as_bf16() const {
        if (dtype != GGML_BF16) throw std::runtime_error("Expected BF16 for " + name);
        return reinterpret_cast<const uint16_t*>(data);
    }

    const float* as_f32() const {
        if (dtype != GGML_F32) throw std::runtime_error("Expected F32 for " + name);
        return reinterpret_cast<const float*>(data);
    }
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    GgufFile(GgufFile&& o) noexcept { *this = std::move(o); }
    GgufFile& operator=(GgufFile&& o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_; o.fd_ = -1;
            base_ = o.base_; o.base_ = nullptr;
            size_ = o.size_; o.size_ = 0;
            alignment_ = o.alignment_;
            tensors_ = std::move(o.tensors_);
            kv_u32_ = std::move(o.kv_u32_);
            kv_f32_ = std::move(o.kv_f32_);
            kv_str_ = std::move(o.kv_str_);
            kv_bool_ = std::move(o.kv_bool_);
            kv_i32_arr_ = std::move(o.kv_i32_arr_);
            kv_bool_arr_ = std::move(o.kv_bool_arr_);
            tokens = std::move(o.tokens);
            token_types = std::move(o.token_types);
            merges = std::move(o.merges);
        }
        return *this;
    }

    void open(const std::string& path, bool load_tokenizer_arrays = false) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to open GGUF: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        base_ = static_cast<const uint8_t*>(p);

        size_t cur = 0;
        auto rd = [&](void* dst, size_t n) {
            if (cur + n > size_) throw std::runtime_error("Unexpected EOF in GGUF: " + path);
            std::memcpy(dst, base_ + cur, n);
            cur += n;
        };
        auto rd_u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
        auto rd_u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
        auto rd_str = [&]() {
            uint64_t n = rd_u64();
            if (cur + n > size_) throw std::runtime_error("String OOB in GGUF");
            std::string s(reinterpret_cast<const char*>(base_ + cur), n);
            cur += n;
            return s;
        };

        char magic[4];
        rd(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Invalid GGUF magic: " + path);
        uint32_t version = rd_u32();
        if (version < 2 || version > 3) throw std::runtime_error("Unsupported GGUF version");
        uint64_t n_tensors = rd_u64();
        uint64_t n_kv = rd_u64();

        std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
            switch (vt) {
                case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: cur += 1; break;
                case GGUF_UINT16: case GGUF_INT16: cur += 2; break;
                case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: cur += 4; break;
                case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: cur += 8; break;
                case GGUF_STRING: { uint64_t n = rd_u64(); cur += n; break; }
                case GGUF_ARRAY: {
                    uint32_t et = rd_u32();
                    uint64_t n = rd_u64();
                    for (uint64_t i = 0; i < n; ++i) skip_val(et);
                    break;
                }
                default: throw std::runtime_error("Unknown GGUF val type");
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rd_str();
            uint32_t vt = rd_u32();
            if (vt == GGUF_UINT32) {
                uint32_t v = rd_u32();
                kv_u32_[k] = v;
                if (k == "general.alignment") alignment_ = v;
            } else if (vt == GGUF_INT32) {
                int32_t v = 0; rd(&v, 4);
                kv_u32_[k] = static_cast<uint32_t>(v);
            } else if (vt == GGUF_FLOAT32) {
                float v = 0.0f; rd(&v, 4);
                kv_f32_[k] = v;
            } else if (vt == GGUF_BOOL) {
                uint8_t v = 0; rd(&v, 1);
                kv_bool_[k] = (v != 0);
            } else if (vt == GGUF_STRING) {
                kv_str_[k] = rd_str();
            } else if (vt == GGUF_ARRAY) {
                uint32_t et = rd_u32();
                uint64_t n = rd_u64();
                if (load_tokenizer_arrays && k == "tokenizer.ggml.tokens" && et == GGUF_STRING) {
                    tokens.resize(n);
                    for (uint64_t j = 0; j < n; ++j) tokens[j] = rd_str();
                } else if (load_tokenizer_arrays && k == "tokenizer.ggml.token_type" && et == GGUF_INT32) {
                    token_types.resize(n);
                    rd(token_types.data(), n * 4);
                } else if (load_tokenizer_arrays && k == "tokenizer.ggml.merges" && et == GGUF_STRING) {
                    merges.resize(n);
                    for (uint64_t j = 0; j < n; ++j) merges[j] = rd_str();
                } else if (et == GGUF_INT32 && n <= 256) {
                    std::vector<int32_t> arr(n);
                    rd(arr.data(), n * 4);
                    kv_i32_arr_[k] = std::move(arr);
                } else if (et == GGUF_BOOL && n <= 256) {
                    std::vector<uint8_t> arr(n);
                    rd(arr.data(), n);
                    kv_bool_arr_[k] = std::move(arr);
                } else {
                    for (uint64_t j = 0; j < n; ++j) skip_val(et);
                }
            } else {
                skip_val(vt);
            }
        }

        std::vector<GgufTensor> list;
        list.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor t;
            t.name = rd_str();
            t.ndims = rd_u32();
            if (t.ndims > 4) throw std::runtime_error("Tensor ndims > 4");
            for (uint32_t d = 0; d < t.ndims; ++d) t.ne[d] = rd_u64();
            t.dtype = rd_u32();
            t.offset = rd_u64();
            list.push_back(std::move(t));
        }
        const uint64_t align = alignment_ ? alignment_ : 32ULL;
        const uint64_t data_off = (cur + align - 1ULL) & ~(align - 1ULL);
        for (auto& t : list) {
            if (data_off + t.offset >= size_) {
                throw std::runtime_error("Tensor offset OOB: " + t.name);
            }
            t.data = base_ + data_off + t.offset;
            tensors_[t.name] = std::move(t);
        }
    }

    void close() {
        if (base_) {
            ::munmap(const_cast<uint8_t*>(base_), size_);
            base_ = nullptr;
            size_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    const GgufTensor& at(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    uint32_t get_u32(const std::string& k, uint32_t def = 0) const {
        auto it = kv_u32_.find(k); return it == kv_u32_.end() ? def : it->second;
    }
    float get_f32(const std::string& k, float def = 0.0f) const {
        auto it = kv_f32_.find(k); return it == kv_f32_.end() ? def : it->second;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        auto it = kv_str_.find(k); return it == kv_str_.end() ? def : it->second;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        auto it = kv_bool_.find(k); return it == kv_bool_.end() ? def : it->second;
    }
    const std::vector<int32_t>& get_i32_arr(const std::string& k) const { return kv_i32_arr_.at(k); }
    const std::vector<uint8_t>& get_bool_arr(const std::string& k) const { return kv_bool_arr_.at(k); }

    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    uint32_t alignment_ = 32;
    std::unordered_map<std::string, GgufTensor> tensors_;
    std::unordered_map<std::string, uint32_t> kv_u32_;
    std::unordered_map<std::string, float> kv_f32_;
    std::unordered_map<std::string, std::string> kv_str_;
    std::unordered_map<std::string, bool> kv_bool_;
    std::unordered_map<std::string, std::vector<int32_t>> kv_i32_arr_;
    std::unordered_map<std::string, std::vector<uint8_t>> kv_bool_arr_;
};

} // namespace eg
