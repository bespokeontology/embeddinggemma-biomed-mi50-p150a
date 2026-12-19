// SPDX-License-Identifier: Apache-2.0
// Zero-Dependency Binary Single-Cell Dataset Format (Isolates offline HDF5/gzip prep from runtime inference!)
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace eg {

enum Subcohort : uint8_t {
    SC_B27POS_AQH = 0,
    SC_B27NEG_AQH = 1,
    SC_CTRL_AQH   = 2,
    SC_AXI_PBMC   = 3,
    SC_HLTH_PBMC  = 4,
    SC_JIA_SF     = 5,
    SC_JIA_BLOOD  = 6,
    SC_NUM        = 7
};

inline const char* subcohort_name(int s) {
    static const char* kNames[SC_NUM] = {
        "GSE178833_B27pos_AqH", "GSE178833_B27neg_AqH", "GSE178833_Ctrl_AqH",
        "GSE194315_AXI_PBMC", "GSE194315_Healthy_PBMC",
        "GSE160097_JIA_SF", "GSE160097_JIA_Blood"
    };
    return kNames[s];
}

enum Tissue : uint8_t { T_AQH = 0, T_PBMC = 1, T_SF = 2 };

struct CellMeta {
    uint8_t subcohort = 0;
    uint8_t tissue = 0;
    uint16_t donor_id = 0;
    uint8_t gate_1a_treg = 0;      // FOXP3 > 0 && (IL2RA > 0 || CTLA4 > 0 || IKZF2 > 0)
    uint8_t gate_1b_eff = 0;       // CD8A > 0 || RORC > 0 || PDCD1 > 0 || TIGIT > 0 || TNF > 0
    uint8_t has_tnf = 0;
    uint8_t has_pd1_tigit = 0;
    float foxp3 = 0.0f;
    float il2ra = 0.0f;
    float ctla4 = 0.0f;
    float ikzf2 = 0.0f;
    float entpd1 = 0.0f;
    float nt5e = 0.0f;
    float adora2a = 0.0f;
    float atic = 0.0f;
    float grk2 = 0.0f;
    float npm1 = 0.0f;
    float hsp90ab1 = 0.0f;
    float tnf = 0.0f;
};
static_assert(sizeof(CellMeta) == 56, "CellMeta must be packed 56 B");

struct ScBinHeader {
    char magic[8];           // "EGSCBIN1"
    uint64_t n_cells;        // 225113
    uint64_t n_seqs;         // n_cells + 2 (purinergic + ribo_stress anchors appended)
    uint64_t n_donors;       // 53
    uint64_t total_tokens;   // sum of all sequence lengths
    uint64_t off_metas;      // offset to CellMeta[n_cells]
    uint64_t off_seq_offs;   // offset to uint64_t[n_seqs + 1]
    uint64_t off_tokens;     // offset to int32_t[total_tokens]
    uint64_t off_donors;     // offset to donor name table (uint32_t len + bytes)
};

class ScPreppedDataset {
public:
    ScPreppedDataset() = default;
    ~ScPreppedDataset() { close(); }
    ScPreppedDataset(const ScPreppedDataset&) = delete;
    ScPreppedDataset& operator=(const ScPreppedDataset&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open prepped SC dataset: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0) { ::close(fd_); fd_ = -1; throw std::runtime_error("fstat failed"); }
        size_ = static_cast<size_t>(st.st_size);
        data_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (data_ == MAP_FAILED) { data_ = nullptr; ::close(fd_); fd_ = -1; throw std::runtime_error("mmap failed"); }
        if (size_ < sizeof(ScBinHeader)) throw std::runtime_error("Truncated EGSCBIN1");
        std::memcpy(&hdr_, data_, sizeof(ScBinHeader));
        if (std::memcmp(hdr_.magic, "EGSCBIN1", 8) != 0) throw std::runtime_error("Invalid EGSCBIN1 magic");
        metas_ = reinterpret_cast<const CellMeta*>(data_ + hdr_.off_metas);
        seq_offs_ = reinterpret_cast<const uint64_t*>(data_ + hdr_.off_seq_offs);
        tokens_ = reinterpret_cast<const int32_t*>(data_ + hdr_.off_tokens);

        const uint8_t* dp = data_ + hdr_.off_donors;
        donor_names_.clear();
        donor_names_.reserve(hdr_.n_donors);
        for (uint64_t i = 0; i < hdr_.n_donors; ++i) {
            uint32_t len = 0;
            std::memcpy(&len, dp, 4);
            dp += 4;
            donor_names_.emplace_back(reinterpret_cast<const char*>(dp), len);
            dp += len;
        }
    }

    void close() {
        if (data_) { ::munmap(const_cast<uint8_t*>(data_), size_); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0;
    }

    uint64_t n_cells() const noexcept { return hdr_.n_cells; }
    uint64_t n_seqs() const noexcept { return hdr_.n_seqs; }
    uint64_t n_donors() const noexcept { return hdr_.n_donors; }
    uint64_t total_tokens() const noexcept { return hdr_.total_tokens; }
    const CellMeta* metas() const noexcept { return metas_; }
    const uint64_t* seq_offs() const noexcept { return seq_offs_; }
    const int32_t* tokens() const noexcept { return tokens_; }
    const std::vector<std::string>& donor_names() const noexcept { return donor_names_; }

    uint32_t seq_len(size_t i) const noexcept {
        return static_cast<uint32_t>(seq_offs_[i + 1] - seq_offs_[i]);
    }
    const int32_t* seq_ptr(size_t i) const noexcept {
        return tokens_ + seq_offs_[i];
    }

private:
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    ScBinHeader hdr_{};
    const CellMeta* metas_ = nullptr;
    const uint64_t* seq_offs_ = nullptr;
    const int32_t* tokens_ = nullptr;
    std::vector<std::string> donor_names_;
};

} // namespace eg
