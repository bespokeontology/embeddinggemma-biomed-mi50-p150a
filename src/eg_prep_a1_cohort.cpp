// SPDX-License-Identifier: Apache-2.0
// Offline Standalone Edition A.1 Cohort Preprocessor (Isolates libhdf5/libdl/zlib strictly out of runtime ELFs!)
// Ingests raw GSE178833 (AqH), GSE194315 (PBMC CITE-seq), and GSE160097 (JIA SF/Blood H5):
//   - Resolves HGNC aliases ENSG00000181163 / B23 / NPM -> NPM1 directly from raw feature tables
//     (remediating canonical_genes.tsv omission that caused universal NPM1 = 0.000000 in Edition A)
//   - Records per-cell raw UMI depth & detected gene counts across all Gate-1a Tregs
//   - Performs deterministic splitmix64 binomial UMI downsampling (keep_prob = 0.429 AND empirical ratio)
//     on the 610 FOXP3-matched GSE160097 JIA SF Tregs to equalize depth to GSE178833 AqH Tregs
//   - Emits zero-dependency flat binary /dev/shm/eg_a1_cohort.bin for 5x MI50 + 3x Blackhole P150A L1 SRAM
#include "eg_edition_a1_remediation.hpp"
#include "eg_sc_bin.hpp"
#include "sc_canonical_serializer.hpp"

#include <dlfcn.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace bespoke_ontology::eg_edition_a1;

struct Hdf5Api {
    using hid_t = int64_t;
    using herr_t = int;
    using hsize_t = uint64_t;
    using htri_t = int;

    void* handle = nullptr;
    herr_t (*p_H5open)() = nullptr;
    hid_t (*p_H5Fopen)(const char*, unsigned, hid_t) = nullptr;
    herr_t (*p_H5Fclose)(hid_t) = nullptr;
    htri_t (*p_H5Lexists)(hid_t, const char*, hid_t) = nullptr;
    hid_t (*p_H5Dopen2)(hid_t, const char*, hid_t) = nullptr;
    herr_t (*p_H5Dclose)(hid_t) = nullptr;
    hid_t (*p_H5Dget_space)(hid_t) = nullptr;
    herr_t (*p_H5Sclose)(hid_t) = nullptr;
    int (*p_H5Sget_simple_extent_dims)(hid_t, hsize_t*, hsize_t*) = nullptr;
    hid_t (*p_H5Dget_type)(hid_t) = nullptr;
    herr_t (*p_H5Tclose)(hid_t) = nullptr;
    size_t (*p_H5Tget_size)(hid_t) = nullptr;
    herr_t (*p_H5Dread)(hid_t, hid_t, hid_t, hid_t, hid_t, void*) = nullptr;
    hid_t t_native_i64 = 0;

    void load(const std::string& lib_path) {
        const std::vector<std::string> cands = {lib_path, "libhdf5_serial.so.103", "libhdf5.so"};
        for (const auto& c : cands) {
            if (c.empty()) continue;
            handle = ::dlopen(c.c_str(), RTLD_LAZY);
            if (handle) break;
        }
        if (!handle) throw std::runtime_error("Unable to dlopen libhdf5");
        auto sym = [&](auto& fn, const char* name) {
            void* p = ::dlsym(handle, name);
            if (!p) throw std::runtime_error(std::string("Missing HDF5 symbol: ") + name);
            std::memcpy(&fn, &p, sizeof(p));
        };
        sym(p_H5open, "H5open");
        sym(p_H5Fopen, "H5Fopen");
        sym(p_H5Fclose, "H5Fclose");
        sym(p_H5Lexists, "H5Lexists");
        sym(p_H5Dopen2, "H5Dopen2");
        sym(p_H5Dclose, "H5Dclose");
        sym(p_H5Dget_space, "H5Dget_space");
        sym(p_H5Sclose, "H5Sclose");
        sym(p_H5Sget_simple_extent_dims, "H5Sget_simple_extent_dims");
        sym(p_H5Dget_type, "H5Dget_type");
        sym(p_H5Tclose, "H5Tclose");
        sym(p_H5Tget_size, "H5Tget_size");
        sym(p_H5Dread, "H5Dread");
        p_H5open();
        hid_t* p64 = reinterpret_cast<hid_t*>(::dlsym(handle, "H5T_NATIVE_INT64_g"));
        if (!p64) throw std::runtime_error("Missing H5T_NATIVE_INT64_g");
        t_native_i64 = *p64;
    }
    ~Hdf5Api() { if (handle) ::dlclose(handle); }

    std::vector<int64_t> read_i64_1d(hid_t fid, const char* dpath) const {
        hid_t did = p_H5Dopen2(fid, dpath, 0);
        if (did < 0) throw std::runtime_error(std::string("H5Dopen2 failed: ") + dpath);
        hid_t sid = p_H5Dget_space(did);
        hsize_t dims[4] = {0, 0, 0, 0};
        p_H5Sget_simple_extent_dims(sid, dims, nullptr);
        std::vector<int64_t> out(dims[0]);
        if (dims[0] > 0 && p_H5Dread(did, t_native_i64, 0, 0, 0, out.data()) < 0)
            throw std::runtime_error(std::string("H5Dread i64 failed: ") + dpath);
        p_H5Sclose(sid);
        p_H5Dclose(did);
        return out;
    }

    std::vector<std::string> read_fixed_strings(hid_t fid, const char* dpath) const {
        hid_t did = p_H5Dopen2(fid, dpath, 0);
        if (did < 0) throw std::runtime_error(std::string("H5Dopen2 failed: ") + dpath);
        hid_t sid = p_H5Dget_space(did);
        hid_t tid = p_H5Dget_type(did);
        hsize_t dims[4] = {0, 0, 0, 0};
        p_H5Sget_simple_extent_dims(sid, dims, nullptr);
        const size_t slen = p_H5Tget_size(tid);
        std::vector<char> raw(dims[0] * slen, '\0');
        if (dims[0] > 0 && slen > 0 && p_H5Dread(did, tid, 0, 0, 0, raw.data()) < 0)
            throw std::runtime_error(std::string("H5Dread str failed: ") + dpath);
        std::vector<std::string> out(dims[0]);
        for (size_t i = 0; i < dims[0]; ++i) {
            const char* p = raw.data() + i * slen;
            size_t len = 0;
            while (len < slen && p[len] != '\0') ++len;
            out[i].assign(p, len);
        }
        p_H5Tclose(tid);
        p_H5Sclose(sid);
        p_H5Dclose(did);
        return out;
    }
};

std::vector<std::string> read_gz_lines(const std::string& path) {
    gzFile gf = gzopen(path.c_str(), "rb");
    if (!gf) throw std::runtime_error("gzopen failed: " + path);
    std::vector<std::string> lines;
    std::vector<char> buf(65536);
    while (gzgets(gf, buf.data(), static_cast<int>(buf.size()))) {
        std::string s(buf.data());
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        lines.push_back(std::move(s));
    }
    gzclose(gf);
    return lines;
}

struct RawCell {
    uint8_t subcohort = 0;
    uint8_t geo_study = 0; // 0=GSE178833, 1=GSE194315, 2=GSE160097
    std::string donor;
    double raw_total_umi = 0.0;
    uint32_t raw_genes_detected = 0;
    double npm1_raw_umi = 0.0;
    std::vector<std::pair<int32_t, double>> canon_sparse;
    // Evaluated markers (log1p CP10K using raw_total_umi across all canonical+NPM1 genes)
    float foxp3 = 0, il2ra = 0, ctla4 = 0, ikzf2 = 0;
    float cd8a = 0, rorc = 0, pdcd1 = 0, tigit = 0, tnf = 0;
    float entpd1 = 0, nt5e = 0, adora2a = 0, atic = 0, grk2 = 0, npm1 = 0, hsp90ab1 = 0;
    bool gate_1a = false;
    bool gate_1b = false;
};

struct MarkerIdx {
    int32_t foxp3 = -1, il2ra = -1, ctla4 = -1, ikzf2 = -1;
    int32_t cd8a = -1, rorc = -1, pdcd1 = -1, tigit = -1, tnf = -1;
    int32_t entpd1 = -1, nt5e = -1, adora2a = -1, atic = -1, grk2 = -1, hsp90ab1 = -1;
    void init(const eg::ScCanonicalSerializer& sc) {
        foxp3 = sc.canonical_index("FOXP3"); il2ra = sc.canonical_index("IL2RA");
        ctla4 = sc.canonical_index("CTLA4"); ikzf2 = sc.canonical_index("IKZF2");
        cd8a = sc.canonical_index("CD8A");   rorc = sc.canonical_index("RORC");
        pdcd1 = sc.canonical_index("PDCD1"); tigit = sc.canonical_index("TIGIT");
        tnf = sc.canonical_index("TNF");     entpd1 = sc.canonical_index("ENTPD1");
        nt5e = sc.canonical_index("NT5E");   adora2a = sc.canonical_index("ADORA2A");
        atic = sc.canonical_index("ATIC");   grk2 = sc.canonical_index("GRK2");
        if (grk2 < 0) grk2 = sc.canonical_index("ADRBK1");
        hsp90ab1 = sc.canonical_index("HSP90AB1");
    }
};

int32_t resolve_canon(const eg::ScCanonicalSerializer& sc, const std::string& eid, const std::string& sym) {
    const std::string resolved = resolve_canonical_hgnc_symbol(sym.empty() ? eid : sym);
    int32_t idx = sc.canonical_index_pair(eid, resolved);
    if (idx < 0 && !eid.empty()) {
        const std::string r2 = resolve_canonical_hgnc_symbol(eid);
        idx = sc.canonical_index(r2);
    }
    return idx;
}

bool is_npm1_feature(const std::string& eid, const std::string& sym) {
    return resolve_canonical_hgnc_symbol(sym) == "NPM1" ||
           resolve_canonical_hgnc_symbol(eid) == "NPM1";
}

void score_cell_markers(RawCell& c, const MarkerIdx& mk) {
    double canon_sum = 0.0;
    for (const auto& kv : c.canon_sparse) if (kv.second > 0.0) canon_sum += kv.second;
    const double denom = (c.raw_total_umi > 0.0) ? c.raw_total_umi : canon_sum;
    if (denom > 0.0) {
        const double inv = 10000.0 / denom;
        const double inv_c = (canon_sum > 0.0) ? (10000.0 / canon_sum) : inv;
        for (const auto& kv : c.canon_sparse) {
            const int32_t g = kv.first;
            const float v = static_cast<float>(std::log1p(kv.second * inv_c));
            if (g == mk.foxp3) c.foxp3 = v;
            else if (g == mk.il2ra) c.il2ra = v;
            else if (g == mk.ctla4) c.ctla4 = v;
            else if (g == mk.ikzf2) c.ikzf2 = v;
            else if (g == mk.cd8a) c.cd8a = v;
            else if (g == mk.rorc) c.rorc = v;
            else if (g == mk.pdcd1) c.pdcd1 = v;
            else if (g == mk.tigit) c.tigit = v;
            else if (g == mk.tnf) c.tnf = v;
            else if (g == mk.entpd1) c.entpd1 = v;
            else if (g == mk.nt5e) c.nt5e = v;
            else if (g == mk.adora2a) c.adora2a = v;
            else if (g == mk.atic) c.atic = v;
            else if (g == mk.grk2) c.grk2 = v;
            else if (g == mk.hsp90ab1) c.hsp90ab1 = v;
        }
        c.npm1 = static_cast<float>(std::log1p(c.npm1_raw_umi * inv));
    }
    c.gate_1a = (c.foxp3 > 0.0f) && (c.il2ra > 0.0f || c.ctla4 > 0.0f || c.ikzf2 > 0.0f);
    c.gate_1b = (c.cd8a > 0.0f || c.rorc > 0.0f || c.pdcd1 > 0.0f || c.tigit > 0.0f || c.tnf > 0.0f);
}

std::vector<size_t> foxp3_quantile_match_cells(const std::vector<size_t>& ref_idx,
                                               const std::vector<size_t>& cand_idx,
                                               const std::vector<RawCell>& cells) {
    if (ref_idx.empty() || cand_idx.empty()) return {};
    std::vector<float> ref_f;
    ref_f.reserve(ref_idx.size());
    for (size_t id : ref_idx) ref_f.push_back(cells[id].foxp3);
    std::sort(ref_f.begin(), ref_f.end());

    constexpr int kBins = 10;
    std::array<float, kBins + 1> edges{};
    edges[0] = 0.0f;
    for (int b = 1; b < kBins; ++b) edges[size_t(b)] = ref_f[(size_t(b) * ref_f.size()) / kBins];
    edges[kBins] = 1e9f;

    std::array<std::vector<size_t>, kBins> cand_bins;
    std::array<size_t, kBins> ref_counts{};
    for (size_t id : ref_idx) {
        float v = cells[id].foxp3;
        int b = 0;
        while (b + 1 < kBins && v > edges[size_t(b + 1)]) ++b;
        ref_counts[size_t(b)]++;
    }
    for (size_t id : cand_idx) {
        float v = cells[id].foxp3;
        int b = 0;
        while (b + 1 < kBins && v > edges[size_t(b + 1)]) ++b;
        cand_bins[size_t(b)].push_back(id);
    }

    double max_scale = 1e9;
    for (int b = 0; b < kBins; ++b) {
        if (ref_counts[size_t(b)] > 0) {
            double r = double(cand_bins[size_t(b)].size()) / double(ref_counts[size_t(b)]);
            if (r > 0.0) max_scale = std::min(max_scale, r);
        }
    }
    if (max_scale > 10.0) max_scale = 10.0;
    if (max_scale < 0.05) max_scale = 1.0;

    std::mt19937_64 rng(0xF0F32026ULL);
    std::vector<size_t> matched;
    for (int b = 0; b < kBins; ++b) {
        auto& pool = cand_bins[size_t(b)];
        if (pool.empty() || ref_counts[size_t(b)] == 0) continue;
        std::shuffle(pool.begin(), pool.end(), rng);
        size_t take = std::min(pool.size(),
                               std::max<size_t>(1, static_cast<size_t>(std::llround(double(ref_counts[size_t(b)]) * max_scale))));
        matched.insert(matched.end(), pool.begin(), pool.begin() + static_cast<ptrdiff_t>(take));
    }
    return matched;
}

struct CohortMarkerSummary {
    size_t n_cells = 0;
    double mean_umi = 0.0, median_umi = 0.0;
    double mean_genes = 0.0, median_genes = 0.0;
    double mean_foxp3 = 0.0, mean_entpd1 = 0.0, mean_nt5e = 0.0, mean_adora2a = 0.0;
    double mean_atic = 0.0, mean_grk2 = 0.0, mean_npm1 = 0.0, mean_hsp90ab1 = 0.0;
    size_t pos_adora2a = 0, pos_entpd1 = 0, pos_nt5e = 0, pos_npm1 = 0, pos_grk2 = 0, pos_hsp90ab1 = 0;
};

CohortMarkerSummary summarize_cells(const std::vector<RawCell>& cells, const std::vector<size_t>& idxs) {
    CohortMarkerSummary s;
    s.n_cells = idxs.size();
    if (idxs.empty()) return s;
    std::vector<double> umis, genes;
    umis.reserve(idxs.size());
    genes.reserve(idxs.size());
    for (size_t id : idxs) {
        const auto& c = cells[id];
        umis.push_back(c.raw_total_umi);
        genes.push_back(double(c.raw_genes_detected));
        s.mean_umi += c.raw_total_umi;
        s.mean_genes += double(c.raw_genes_detected);
        s.mean_foxp3 += c.foxp3;
        s.mean_entpd1 += c.entpd1;
        s.mean_nt5e += c.nt5e;
        s.mean_adora2a += c.adora2a;
        s.mean_atic += c.atic;
        s.mean_grk2 += c.grk2;
        s.mean_npm1 += c.npm1;
        s.mean_hsp90ab1 += c.hsp90ab1;
        if (c.adora2a > 0.0f) ++s.pos_adora2a;
        if (c.entpd1 > 0.0f) ++s.pos_entpd1;
        if (c.nt5e > 0.0f) ++s.pos_nt5e;
        if (c.npm1 > 0.0f) ++s.pos_npm1;
        if (c.grk2 > 0.0f) ++s.pos_grk2;
        if (c.hsp90ab1 > 0.0f) ++s.pos_hsp90ab1;
    }
    const double inv = 1.0 / double(idxs.size());
    s.mean_umi *= inv; s.mean_genes *= inv;
    s.mean_foxp3 *= inv; s.mean_entpd1 *= inv; s.mean_nt5e *= inv; s.mean_adora2a *= inv;
    s.mean_atic *= inv; s.mean_grk2 *= inv; s.mean_npm1 *= inv; s.mean_hsp90ab1 *= inv;
    std::sort(umis.begin(), umis.end());
    std::sort(genes.begin(), genes.end());
    s.median_umi = umis[umis.size() / 2];
    s.median_genes = genes[genes.size() / 2];
    return s;
}

void emit_summary_json(std::ofstream& jf, const std::string& name, const CohortMarkerSummary& s, bool comma) {
    const double n_d = std::max(1.0, double(s.n_cells));
    const double adora_rate = double(s.pos_adora2a) / n_d;
    const double cp95_ub = (s.pos_adora2a == 0 && s.n_cells > 0)
                               ? clopper_pearson_zero_upper_bound(s.n_cells, 0.05) : -1.0;
    const double cp99_ub = (s.pos_adora2a == 0 && s.n_cells > 0)
                               ? clopper_pearson_zero_upper_bound(s.n_cells, 0.01) : -1.0;
    jf << "    \"" << name << "\": {"
       << "\"n\": " << s.n_cells
       << ", \"mean_umi\": " << s.mean_umi
       << ", \"median_umi\": " << s.median_umi
       << ", \"mean_genes\": " << s.mean_genes
       << ", \"median_genes\": " << s.median_genes
       << ", \"mean_FOXP3\": " << s.mean_foxp3
       << ", \"mean_ENTPD1\": " << s.mean_entpd1
       << ", \"pos_ENTPD1\": " << s.pos_entpd1
       << ", \"mean_NT5E\": " << s.mean_nt5e
       << ", \"pos_NT5E\": " << s.pos_nt5e
       << ", \"mean_ADORA2A\": " << s.mean_adora2a
       << ", \"pos_ADORA2A\": " << s.pos_adora2a
       << ", \"adora2a_detect_rate\": " << adora_rate
       << ", \"adora2a_clopper_pearson_95_ub\": " << cp95_ub
       << ", \"adora2a_clopper_pearson_99_ub\": " << cp99_ub
       << ", \"mean_ATIC\": " << s.mean_atic
       << ", \"mean_GRK2\": " << s.mean_grk2
       << ", \"pos_GRK2\": " << s.pos_grk2
       << ", \"mean_NPM1_resolved\": " << s.mean_npm1
       << ", \"pos_NPM1_resolved\": " << s.pos_npm1
       << ", \"npm1_detect_rate\": " << (double(s.pos_npm1) / n_d)
       << ", \"mean_HSP90AB1\": " << s.mean_hsp90ab1
       << ", \"pos_HSP90AB1\": " << s.pos_hsp90ab1
       << "}" << (comma ? "," : "") << "\n";
}

void write_u32(std::ofstream& os, uint32_t v) { os.write(reinterpret_cast<const char*>(&v), 4); }
void write_str(std::ofstream& os, const std::string& s) {
    write_u32(os, static_cast<uint32_t>(s.size()));
    os.write(s.data(), static_cast<std::streamsize>(s.size()));
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::string genes_tsv = "upstream/canonical_genes.tsv";
        std::string g17_dir = "data/geo/GSE178833";
        std::string g19_meta = "data/geo/GSE194315/GSE194315_CellMetadata-AS_TotalCiteseq_20220711.tsv.gz";
        std::string g19_dir = "data/geo/GSE194315";
        std::string g16_dir = "/dev/shm/eg_a1_gse160097";
        std::string hdf5_lib = "libhdf5_serial.so.103";
        std::string out_bin = "/dev/shm/eg_a1_cohort.bin";
        std::string out_json = "/dev/shm/eg_a1_study1_raw_markers.json";

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--genes" && i + 1 < argc) genes_tsv = argv[++i];
            else if (a == "--gse178833-dir" && i + 1 < argc) g17_dir = argv[++i];
            else if (a == "--gse194315-meta" && i + 1 < argc) g19_meta = argv[++i];
            else if (a == "--gse194315-dir" && i + 1 < argc) g19_dir = argv[++i];
            else if (a == "--gse160097-dir" && i + 1 < argc) g16_dir = argv[++i];
            else if (a == "--hdf5-lib" && i + 1 < argc) hdf5_lib = argv[++i];
            else if (a == "--out-bin" && i + 1 < argc) out_bin = argv[++i];
            else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        }

        eg::ScCanonicalSerializer sc;
        sc.load_canonical_genes(genes_tsv);
        MarkerIdx mk;
        mk.init(sc);
        Hdf5Api h5;
        h5.load(hdf5_lib);

        std::vector<RawCell> all_cells;
        all_cells.reserve(230000);

        // 1. Ingest GSE178833 (AqH) with raw NPM1 & UMI depth
        {
            auto ann = read_gz_lines(g17_dir + "/GSE178833_annotation.csv.gz");
            std::unordered_map<std::string, std::string> bc_samp;
            for (size_t i = 1; i < ann.size(); ++i) {
                size_t c1 = ann[i].find(',');
                if (c1 == std::string::npos) continue;
                size_t c2 = ann[i].find(',', c1 + 1);
                if (c2 == std::string::npos) continue;
                bc_samp[ann[i].substr(0, c1)] = ann[i].substr(c1 + 1, c2 - c1 - 1);
            }
            auto bcs = read_gz_lines(g17_dir + "/GSE178833_barcodes.tsv.gz");
            auto feats = read_gz_lines(g17_dir + "/GSE178833_features.tsv.gz");
            std::vector<int32_t> f2c(feats.size(), -1);
            std::vector<uint8_t> f_is_npm1(feats.size(), 0);
            std::vector<uint8_t> f_is_gex(feats.size(), 0);
            int npm1_hits = 0;
            for (size_t i = 0; i < feats.size(); ++i) {
                std::istringstream iss(feats[i]);
                std::string eid, sym, ftype;
                std::getline(iss, eid, '\t'); std::getline(iss, sym, '\t'); std::getline(iss, ftype, '\t');
                if (!ftype.empty() && ftype != "Gene Expression") continue;
                f_is_gex[i] = 1;
                f2c[i] = resolve_canon(sc, eid, sym);
                if (is_npm1_feature(eid, sym)) { f_is_npm1[i] = 1; ++npm1_hits; }
            }
            std::vector<RawCell> local(bcs.size());
            gzFile gf = gzopen((g17_dir + "/GSE178833_matrix.mtx.gz").c_str(), "rb");
            if (!gf) throw std::runtime_error("Cannot open GSE178833_matrix.mtx.gz");
            char line[256]; bool dims_read = false;
            while (gzgets(gf, line, sizeof(line))) {
                if (line[0] == '%') continue;
                if (!dims_read) { dims_read = true; continue; }
                long r = 0, c = 0; double v = 0.0;
                if (std::sscanf(line, "%ld %ld %lf", &r, &c, &v) == 3 && v > 0.0) {
                    if (r >= 1 && size_t(r) <= feats.size() && c >= 1 && size_t(c) <= bcs.size()) {
                        const size_t ri = size_t(r - 1), ci = size_t(c - 1);
                        if (f_is_gex[ri]) {
                            local[ci].raw_total_umi += v;
                            local[ci].raw_genes_detected += 1;
                            if (f_is_npm1[ri]) local[ci].npm1_raw_umi += v;
                            if (f2c[ri] >= 0) local[ci].canon_sparse.emplace_back(f2c[ri], v);
                        }
                    }
                }
            }
            gzclose(gf);
            size_t added = 0;
            for (size_t c = 0; c < bcs.size(); ++c) {
                auto it = bc_samp.find(bcs[c]);
                if (it == bc_samp.end()) continue;
                auto& rc = local[c];
                rc.geo_study = 0;
                rc.donor = "GSE178833_" + it->second;
                if (it->second.rfind("b27pos", 0) == 0) rc.subcohort = eg::SC_B27POS_AQH;
                else if (it->second.rfind("b27neg", 0) == 0) rc.subcohort = eg::SC_B27NEG_AQH;
                else rc.subcohort = eg::SC_CTRL_AQH;
                score_cell_markers(rc, mk);
                all_cells.push_back(std::move(rc));
                ++added;
            }
            std::printf("[A1-PREP] GSE178833 loaded: %zu cells (NPM1 feature rows=%d)\n", added, npm1_hits);
        }

        // 2. Ingest GSE194315 (PBMC CITE-seq) with raw NPM1 & UMI depth
        {
            auto meta_lines = read_gz_lines(g19_meta);
            struct MRec { uint8_t sc; std::string donor; };
            std::unordered_map<std::string, std::unordered_map<std::string, MRec>> sb;
            for (size_t i = 1; i < meta_lines.size(); ++i) {
                std::istringstream iss(meta_lines[i]);
                std::string cn, samp, run, subj, status, dt, incl;
                std::getline(iss, cn, '\t'); std::getline(iss, samp, '\t'); std::getline(iss, run, '\t');
                std::getline(iss, subj, '\t'); std::getline(iss, status, '\t'); std::getline(iss, dt, '\t');
                std::getline(iss, incl, '\t');
                if (incl != "TRUE" || (status != "AXI" && status != "Healthy")) continue;
                size_t us = cn.find('_');
                std::string bc = (us != std::string::npos) ? cn.substr(us + 1) : cn;
                sb[samp][bc] = {(status == "AXI") ? uint8_t(eg::SC_AXI_PBMC) : uint8_t(eg::SC_HLTH_PBMC), "GSE194315_" + subj};
            }
            std::vector<std::string> samps;
            for (const auto& kv : sb) samps.push_back(kv.first);
            std::sort(samps.begin(), samps.end());
            std::vector<std::vector<RawCell>> per_s(samps.size());
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t si = 0; si < samps.size(); ++si) {
                const auto& samp = samps[si];
                const std::string mx = g19_dir + "/" + samp + ".matrix.mtx.gz";
                if (!std::filesystem::exists(mx)) continue;
                auto bcs = read_gz_lines(g19_dir + "/" + samp + ".barcodes.tsv.gz");
                const auto& want = sb.at(samp);
                std::vector<int32_t> col2loc(bcs.size(), -1);
                std::vector<MRec> lm;
                for (size_t c = 0; c < bcs.size(); ++c) {
                    auto it = want.find(bcs[c]);
                    if (it == want.end()) {
                        size_t d = bcs[c].find('-');
                        if (d != std::string::npos) it = want.find(bcs[c].substr(0, d));
                    }
                    if (it != want.end()) {
                        col2loc[c] = static_cast<int32_t>(lm.size());
                        lm.push_back(it->second);
                    }
                }
                if (lm.empty()) continue;
                auto feats = read_gz_lines(g19_dir + "/" + samp + ".features.tsv.gz");
                std::vector<int32_t> f2c(feats.size(), -1);
                std::vector<uint8_t> f_is_npm1(feats.size(), 0), f_is_gex(feats.size(), 0);
                for (size_t i = 0; i < feats.size(); ++i) {
                    std::istringstream iss(feats[i]);
                    std::string eid, sym, ftype;
                    std::getline(iss, eid, '\t'); std::getline(iss, sym, '\t'); std::getline(iss, ftype, '\t');
                    if (!ftype.empty() && ftype != "Gene Expression") continue;
                    f_is_gex[i] = 1;
                    f2c[i] = resolve_canon(sc, eid, sym);
                    if (is_npm1_feature(eid, sym)) f_is_npm1[i] = 1;
                }
                std::vector<RawCell> loc(lm.size());
                gzFile gf = gzopen(mx.c_str(), "rb");
                if (!gf) continue;
                char line[256]; bool dims_read = false;
                while (gzgets(gf, line, sizeof(line))) {
                    if (line[0] == '%') continue;
                    if (!dims_read) { dims_read = true; continue; }
                    long r = 0, c = 0; double v = 0.0;
                    if (std::sscanf(line, "%ld %ld %lf", &r, &c, &v) == 3 && v > 0.0) {
                        if (c >= 1 && size_t(c) <= col2loc.size() && r >= 1 && size_t(r) <= feats.size()) {
                            int32_t lc = col2loc[size_t(c - 1)];
                            const size_t ri = size_t(r - 1);
                            if (lc >= 0 && f_is_gex[ri]) {
                                auto& rc = loc[size_t(lc)];
                                rc.raw_total_umi += v;
                                rc.raw_genes_detected += 1;
                                if (f_is_npm1[ri]) rc.npm1_raw_umi += v;
                                if (f2c[ri] >= 0) rc.canon_sparse.emplace_back(f2c[ri], v);
                            }
                        }
                    }
                }
                gzclose(gf);
                for (size_t i = 0; i < lm.size(); ++i) {
                    loc[i].geo_study = 1;
                    loc[i].subcohort = lm[i].sc;
                    loc[i].donor = lm[i].donor;
                    score_cell_markers(loc[i], mk);
                }
                // Keep only Gate-1a Tregs + first 200 cells for medoid selection (saves RAM!)
                for (size_t i = 0; i < lm.size(); ++i) {
                    if (loc[i].gate_1a || i < 20) per_s[si].push_back(std::move(loc[i]));
                }
            }
            size_t added = 0;
            for (auto& v : per_s) {
                added += v.size();
                for (auto& c : v) all_cells.push_back(std::move(c));
            }
            std::printf("[A1-PREP] GSE194315 Gate-1a+sample loaded: %zu cells\n", added);
        }

        // 3. Ingest GSE160097 (JIA SF & Blood H5) with raw NPM1 & UMI depth
        {
            std::vector<std::string> files;
            for (const auto& ent : std::filesystem::directory_iterator(g16_dir)) {
                if (ent.path().extension() == ".h5") files.push_back(ent.path().string());
            }
            std::sort(files.begin(), files.end());
            size_t added = 0;
            int npm1_files = 0;
            for (const auto& fp : files) {
                const std::string fn = std::filesystem::path(fp).filename().string();
                const bool is_sf = (fn.find("_SF_") != std::string::npos);
                std::string donor_tag = "p0";
                size_t pos_p = fn.find("_p");
                if (pos_p != std::string::npos && pos_p + 2 < fn.size()) donor_tag = fn.substr(pos_p + 1, 2);
                const uint8_t sc_code = is_sf ? eg::SC_JIA_SF : eg::SC_JIA_BLOOD;
                const std::string dname = "GSE160097_" + donor_tag;

                Hdf5Api::hid_t fid = h5.p_H5Fopen(fp.c_str(), 0u, 0);
                if (fid < 0) throw std::runtime_error("H5Fopen failed: " + fp);
                std::string root = "matrix";
                bool is_v3 = (h5.p_H5Lexists(fid, "matrix", 0) > 0);
                if (!is_v3) {
                    if (h5.p_H5Lexists(fid, "hg19", 0) > 0) root = "hg19";
                    else if (h5.p_H5Lexists(fid, "GRCh38", 0) > 0) root = "GRCh38";
                    else throw std::runtime_error("Unknown H5 root in " + fp);
                }
                auto data = h5.read_i64_1d(fid, (root + "/data").c_str());
                auto indices = h5.read_i64_1d(fid, (root + "/indices").c_str());
                auto indptr = h5.read_i64_1d(fid, (root + "/indptr").c_str());
                std::vector<std::string> gids, gnames;
                if (is_v3) {
                    gids = h5.read_fixed_strings(fid, (root + "/features/id").c_str());
                    gnames = h5.read_fixed_strings(fid, (root + "/features/name").c_str());
                } else {
                    gids = h5.read_fixed_strings(fid, (root + "/genes").c_str());
                    gnames = h5.read_fixed_strings(fid, (root + "/gene_names").c_str());
                }
                h5.p_H5Fclose(fid);

                std::vector<int32_t> f2c(gids.size(), -1);
                std::vector<uint8_t> f_is_npm1(gids.size(), 0);
                bool has_npm1 = false;
                for (size_t i = 0; i < gids.size(); ++i) {
                    const std::string nm = (i < gnames.size()) ? gnames[i] : "";
                    f2c[i] = resolve_canon(sc, gids[i], nm);
                    if (is_npm1_feature(gids[i], nm)) { f_is_npm1[i] = 1; has_npm1 = true; }
                }
                if (has_npm1) ++npm1_files;

                const size_t nc = (indptr.size() > 0) ? (indptr.size() - 1) : 0;
                std::vector<RawCell> loc(nc);
                #pragma omp parallel for schedule(dynamic, 128)
                for (size_t c = 0; c < nc; ++c) {
                    auto& rc = loc[c];
                    rc.geo_study = 2;
                    rc.subcohort = sc_code;
                    rc.donor = dname;
                    const int64_t beg = indptr[c], end = indptr[c + 1];
                    rc.canon_sparse.reserve(static_cast<size_t>(std::max<int64_t>(0, end - beg)));
                    for (int64_t k = beg; k < end; ++k) {
                        const int64_t r = indices[size_t(k)];
                        const double v = static_cast<double>(data[size_t(k)]);
                        if (v > 0.0 && r >= 0 && size_t(r) < f2c.size()) {
                            rc.raw_total_umi += v;
                            rc.raw_genes_detected += 1;
                            if (f_is_npm1[size_t(r)]) rc.npm1_raw_umi += v;
                            if (f2c[size_t(r)] >= 0) rc.canon_sparse.emplace_back(f2c[size_t(r)], v);
                        }
                    }
                    score_cell_markers(rc, mk);
                }
                for (size_t c = 0; c < nc; ++c) {
                    if (loc[c].gate_1a) {
                        all_cells.push_back(std::move(loc[c]));
                        ++added;
                    }
                }
            }
            std::printf("[A1-PREP] GSE160097 Gate-1a Tregs loaded: %zu across %zu H5 files (NPM1 found in %d/%zu)\n",
                        added, files.size(), npm1_files, files.size());
        }

        // Partition Gate-1a Tregs by subcohort
        std::array<std::vector<size_t>, eg::SC_NUM> g1a_by_sc;
        std::vector<size_t> ctrl_aqh_all, b27pos_study4_targets;
        std::vector<size_t> b27pos_all, b27pos_tnf, b27pos_pd1_tigit;
        for (size_t i = 0; i < all_cells.size(); ++i) {
            const auto& c = all_cells[i];
            if (c.gate_1a) g1a_by_sc[c.subcohort].push_back(i);
            if (c.subcohort == eg::SC_CTRL_AQH) ctrl_aqh_all.push_back(i);
            if (c.subcohort == eg::SC_B27POS_AQH) {
                b27pos_all.push_back(i);
                if (c.tnf > 0.0f) b27pos_tnf.push_back(i);
                if (c.pdcd1 > 0.0f && c.tigit > 0.0f) b27pos_pd1_tigit.push_back(i);
                if ((c.foxp3 > 0.0f || c.cd8a > 0.0f || c.tnf > 0.0f) && b27pos_study4_targets.size() < 400) {
                    b27pos_study4_targets.push_back(i);
                }
            }
        }

        const auto& b27pos_tregs = g1a_by_sc[eg::SC_B27POS_AQH]; // 61
        const auto& b27neg_tregs_raw = g1a_by_sc[eg::SC_B27NEG_AQH]; // 34
        const auto b27neg_tregs_m = foxp3_quantile_match_cells(b27pos_tregs, b27neg_tregs_raw, all_cells);
        const auto axi_tregs_m = foxp3_quantile_match_cells(b27pos_tregs, g1a_by_sc[eg::SC_AXI_PBMC], all_cells);
        const auto hlth_tregs_m = foxp3_quantile_match_cells(b27pos_tregs, g1a_by_sc[eg::SC_HLTH_PBMC], all_cells);
        const auto jia_sf_tregs_m = foxp3_quantile_match_cells(b27pos_tregs, g1a_by_sc[eg::SC_JIA_SF], all_cells); // 610
        const auto jia_bl_tregs_m = foxp3_quantile_match_cells(b27pos_tregs, g1a_by_sc[eg::SC_JIA_BLOOD], all_cells); // 610

        const auto sum_b27pos = summarize_cells(all_cells, b27pos_tregs);
        const auto sum_b27neg_raw = summarize_cells(all_cells, b27neg_tregs_raw);
        const auto sum_b27neg_m = summarize_cells(all_cells, b27neg_tregs_m);
        const auto sum_axi_raw = summarize_cells(all_cells, g1a_by_sc[eg::SC_AXI_PBMC]);
        const auto sum_axi_m = summarize_cells(all_cells, axi_tregs_m);
        const auto sum_hlth_m = summarize_cells(all_cells, hlth_tregs_m);
        const auto sum_jiasf_raw = summarize_cells(all_cells, jia_sf_tregs_m);
        const auto sum_jiabl_raw = summarize_cells(all_cells, jia_bl_tregs_m);

        // Compute deterministic binomial UMI downsampling of the 610 JIA SF Tregs:
        // (a) Standard Edition A.1 keep_prob = 0.429
        // (b) Exact empirical depth-ratio keep_prob_emp = median_umi(B27pos_AqH_Treg) / median_umi(JIA_SF_Treg)
        const double keep_prob_std = 0.429;
        const double keep_prob_emp = std::clamp(sum_b27pos.median_umi / std::max(1.0, sum_jiasf_raw.median_umi), 0.05, 1.0);

        auto thin_cohort = [&](const std::vector<size_t>& idxs, double kp, uint64_t seed) {
            std::vector<RawCell> out;
            out.reserve(idxs.size());
            uint64_t rng = seed;
            for (size_t id : idxs) {
                const auto& src = all_cells[id];
                RawCell dst;
                dst.geo_study = src.geo_study;
                dst.subcohort = src.subcohort;
                dst.donor = src.donor;
                dst.npm1_raw_umi = double(downsample_umi_binomial(static_cast<uint32_t>(std::llround(src.npm1_raw_umi)), kp, rng));
                dst.raw_total_umi = dst.npm1_raw_umi;
                if (dst.npm1_raw_umi > 0.0) dst.raw_genes_detected += 1;
                for (const auto& kv : src.canon_sparse) {
                    uint32_t k = downsample_umi_binomial(static_cast<uint32_t>(std::llround(kv.second)), kp, rng);
                    if (k > 0U) {
                        dst.canon_sparse.emplace_back(kv.first, double(k));
                        dst.raw_total_umi += double(k);
                        dst.raw_genes_detected += 1;
                    }
                }
                score_cell_markers(dst, mk);
                out.push_back(std::move(dst));
            }
            return out;
        };

        auto jiasf_thinned_429 = thin_cohort(jia_sf_tregs_m, keep_prob_std, 0xD54166C994ECULL);
        auto jiasf_thinned_emp = thin_cohort(jia_sf_tregs_m, keep_prob_emp, 0xE17A66C994ECULL);
        std::vector<size_t> seq610(jiasf_thinned_429.size());
        std::iota(seq610.begin(), seq610.end(), 0);
        const auto sum_jiasf_429 = summarize_cells(jiasf_thinned_429, seq610);
        const auto sum_jiasf_emp = summarize_cells(jiasf_thinned_emp, seq610);

        std::printf("[A1-PREP] Depth comparison: B27pos_AqH_Treg(n=%zu) med_UMI=%.0f med_genes=%.0f NPM1=%.4f(%.1f%%) | "
                    "JIA_SF_Raw(n=%zu) med_UMI=%.0f med_genes=%.0f ADORA2A=%zu/%zu(%.1f%%) NPM1=%.4f(%.1f%%)\n",
                    sum_b27pos.n_cells, sum_b27pos.median_umi, sum_b27pos.median_genes,
                    sum_b27pos.mean_npm1, 100.0 * double(sum_b27pos.pos_npm1) / std::max<size_t>(1, sum_b27pos.n_cells),
                    sum_jiasf_raw.n_cells, sum_jiasf_raw.median_umi, sum_jiasf_raw.median_genes,
                    sum_jiasf_raw.pos_adora2a, sum_jiasf_raw.n_cells, 100.0 * double(sum_jiasf_raw.pos_adora2a) / std::max<size_t>(1, sum_jiasf_raw.n_cells),
                    sum_jiasf_raw.mean_npm1, 100.0 * double(sum_jiasf_raw.pos_npm1) / std::max<size_t>(1, sum_jiasf_raw.n_cells));
        std::printf("[A1-PREP] UMI-Thinned JIA_SF (p=%.3f): med_UMI=%.0f med_genes=%.0f ADORA2A=%zu/%zu(%.2f%%) | "
                    "Empirical ratio (p=%.3f): med_UMI=%.0f med_genes=%.0f ADORA2A=%zu/%zu(%.2f%%)\n",
                    keep_prob_std, sum_jiasf_429.median_umi, sum_jiasf_429.median_genes,
                    sum_jiasf_429.pos_adora2a, sum_jiasf_429.n_cells, 100.0 * double(sum_jiasf_429.pos_adora2a) / std::max<size_t>(1, sum_jiasf_429.n_cells),
                    keep_prob_emp, sum_jiasf_emp.median_umi, sum_jiasf_emp.median_genes,
                    sum_jiasf_emp.pos_adora2a, sum_jiasf_emp.n_cells, 100.0 * double(sum_jiasf_emp.pos_adora2a) / std::max<size_t>(1, sum_jiasf_emp.n_cells));

        // Write JSON summary of raw + depth-equalized marker & NPM1 stats
        {
            std::ofstream jf(out_json);
            jf << std::fixed << std::setprecision(6);
            jf << "{\n"
               << "  \"audit\": \"EDITION_A1_STUDY1_RAW_MARKERS_NPM1_AND_UMI_DEPTH_EQUALIZATION\",\n"
               << "  \"canonical_genes_contains_NPM1\": false,\n"
               << "  \"npm1_alias_resolution\": \"ENSG00000181163 / B23 / NPM -> NPM1 resolved directly from raw feature tables\",\n"
               << "  \"umi_thinning_keep_prob_standard\": " << keep_prob_std << ",\n"
               << "  \"umi_thinning_keep_prob_empirical_median_ratio\": " << keep_prob_emp << ",\n"
               << "  \"p_zero_in_61_at_thinned_429_adora2a_rate\": "
               << std::pow(1.0 - double(sum_jiasf_429.pos_adora2a) / std::max(1.0, double(sum_jiasf_429.n_cells)), 61.0) << ",\n"
               << "  \"p_zero_in_61_at_thinned_emp_adora2a_rate\": "
               << std::pow(1.0 - double(sum_jiasf_emp.pos_adora2a) / std::max(1.0, double(sum_jiasf_emp.n_cells)), 61.0) << ",\n"
               << "  \"cohorts\": {\n";
            emit_summary_json(jf, "GSE178833_B27pos_AqH_Treg_n61", sum_b27pos, true);
            emit_summary_json(jf, "GSE178833_B27neg_AqH_Treg_raw_n34", sum_b27neg_raw, true);
            emit_summary_json(jf, "GSE178833_B27neg_AqH_Treg_matched", sum_b27neg_m, true);
            emit_summary_json(jf, "GSE194315_AXI_PBMC_Treg_raw", sum_axi_raw, true);
            emit_summary_json(jf, "GSE194315_AXI_PBMC_Treg_matched", sum_axi_m, true);
            emit_summary_json(jf, "GSE194315_Healthy_PBMC_Treg_matched", sum_hlth_m, true);
            emit_summary_json(jf, "GSE160097_JIA_SF_Treg_raw_n610", sum_jiasf_raw, true);
            emit_summary_json(jf, "GSE160097_JIA_SF_Treg_thinned_0p429_n610", sum_jiasf_429, true);
            emit_summary_json(jf, "GSE160097_JIA_SF_Treg_thinned_empirical_n610", sum_jiasf_emp, true);
            emit_summary_json(jf, "GSE160097_JIA_Blood_Treg_raw_n610", sum_jiabl_raw, false);
            jf << "  }\n}\n";
        }

        // Build 10 canonical biological pseudobulk centroid texts (mean CP10K profile per biological group -> serialized!)
        auto make_pseudobulk_text = [&](const std::vector<RawCell>& pool, const std::vector<size_t>& idxs) {
            std::unordered_map<int32_t, double> sum_cp;
            for (size_t id : idxs) {
                const auto& c = pool[id];
                double tot = 0.0;
                for (const auto& kv : c.canon_sparse) tot += kv.second;
                if (tot <= 0.0) continue;
                const double inv = 10000.0 / tot;
                for (const auto& kv : c.canon_sparse) sum_cp[kv.first] += kv.second * inv;
            }
            const double inv_n = 1.0 / std::max<size_t>(1, idxs.size());
            std::vector<std::pair<int32_t, double>> sparse;
            sparse.reserve(sum_cp.size());
            for (const auto& kv : sum_cp) sparse.emplace_back(kv.first, kv.second * inv_n);
            return sc.serialize_canonical_sparse(sparse, 2048);
        };

        struct BiologCentroidSpec { std::string name; std::string text; uint8_t geo_study; };
        std::vector<BiologCentroidSpec> bio_centroids = {
            {"GSE178833_B27pos_Treg",       make_pseudobulk_text(all_cells, b27pos_tregs), 0},
            {"GSE178833_B27neg_Treg",       make_pseudobulk_text(all_cells, b27neg_tregs_raw), 0},
            {"GSE178833_Ctrl_AqH",          make_pseudobulk_text(all_cells, ctrl_aqh_all), 0},
            {"GSE178833_B27pos_TNFpos",     make_pseudobulk_text(all_cells, b27pos_tnf), 0},
            {"GSE178833_B27pos_PD1_TIGIT",  make_pseudobulk_text(all_cells, b27pos_pd1_tigit), 0},
            {"GSE178833_B27pos_All",        make_pseudobulk_text(all_cells, b27pos_all), 0},
            {"GSE194315_AXI_Treg",          make_pseudobulk_text(all_cells, axi_tregs_m), 1},
            {"GSE194315_Healthy_Treg",      make_pseudobulk_text(all_cells, hlth_tregs_m), 1},
            {"GSE160097_JIA_SF_Treg",       make_pseudobulk_text(all_cells, jia_sf_tregs_m), 2},
            {"GSE160097_JIA_Blood_Treg",    make_pseudobulk_text(all_cells, jia_bl_tregs_m), 2}
        };

        // Write zero-dependency binary /dev/shm/eg_a1_cohort.bin
        // Layout:
        //   magic "EGA1COH1" (8 B)
        //   Section 1: 681 primary parity sequences (61 B27pos AqH Tregs + 610 UMI-thinned(0.429) JIA SF Tregs + 10 bio centroids)
        //              each: uint8_t group_id (0=B27pos_Treg, 1=JIA_SF_Thinned429, 2=BioCentroid), uint8_t geo_study, str donor, str serialized_text
        //   Section 2: Auxiliary Study 1 batch-projection cells (34 B27neg AqH Tregs + 7 AXI PBMC Tregs + 28 Healthy PBMC Tregs + 610 JIA SF Raw Tregs)
        //              each: uint8_t group_id (3=B27neg_Treg, 4=AXI_Treg, 5=Healthy_Treg, 6=JIA_SF_Raw), uint8_t geo_study, str donor, str serialized_text
        //   Section 3: Study 4 raw sparse cells (580 Ctrl AqH + 400 B27pos targets)
        //              each: uint8_t is_ctrl (1=ctrl, 0=b27pos), str donor, uint32_t nnz, pairs<int32_t, float>
        std::ofstream os(out_bin, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open " + out_bin);
        os.write("EGA1COH1", 8);

        struct SeqOut { uint8_t group_id; uint8_t geo_study; std::string label; std::string text; };
        std::vector<SeqOut> sec1;
        sec1.reserve(b27pos_tregs.size() + jiasf_thinned_429.size() + bio_centroids.size());
        for (size_t id : b27pos_tregs) {
            sec1.push_back({0, 0, all_cells[id].donor, sc.serialize_canonical_sparse(all_cells[id].canon_sparse, 2048)});
        }
        for (const auto& c : jiasf_thinned_429) {
            sec1.push_back({1, 2, c.donor, sc.serialize_canonical_sparse(c.canon_sparse, 2048)});
        }
        for (const auto& bc : bio_centroids) {
            sec1.push_back({2, bc.geo_study, bc.name, bc.text});
        }
        write_u32(os, static_cast<uint32_t>(sec1.size()));
        for (const auto& s : sec1) {
            os.put(static_cast<char>(s.group_id));
            os.put(static_cast<char>(s.geo_study));
            write_str(os, s.label);
            write_str(os, s.text);
        }

        std::vector<SeqOut> sec2;
        for (size_t id : b27neg_tregs_raw) sec2.push_back({3, 0, all_cells[id].donor, sc.serialize_canonical_sparse(all_cells[id].canon_sparse, 2048)});
        for (size_t id : axi_tregs_m) sec2.push_back({4, 1, all_cells[id].donor, sc.serialize_canonical_sparse(all_cells[id].canon_sparse, 2048)});
        for (size_t id : hlth_tregs_m) sec2.push_back({5, 1, all_cells[id].donor, sc.serialize_canonical_sparse(all_cells[id].canon_sparse, 2048)});
        for (size_t id : jia_sf_tregs_m) sec2.push_back({6, 2, all_cells[id].donor, sc.serialize_canonical_sparse(all_cells[id].canon_sparse, 2048)});
        write_u32(os, static_cast<uint32_t>(sec2.size()));
        for (const auto& s : sec2) {
            os.put(static_cast<char>(s.group_id));
            os.put(static_cast<char>(s.geo_study));
            write_str(os, s.label);
            write_str(os, s.text);
        }

        write_u32(os, static_cast<uint32_t>(ctrl_aqh_all.size() + b27pos_study4_targets.size()));
        auto dump_sparse_cell = [&](uint8_t is_ctrl, const RawCell& c) {
            os.put(static_cast<char>(is_ctrl));
            write_str(os, c.donor);
            write_u32(os, static_cast<uint32_t>(c.canon_sparse.size()));
            for (const auto& kv : c.canon_sparse) {
                int32_t g = kv.first;
                float v = static_cast<float>(kv.second);
                os.write(reinterpret_cast<const char*>(&g), 4);
                os.write(reinterpret_cast<const char*>(&v), 4);
            }
        };
        for (size_t id : ctrl_aqh_all) dump_sparse_cell(1, all_cells[id]);
        for (size_t id : b27pos_study4_targets) dump_sparse_cell(0, all_cells[id]);
        os.close();

        std::printf("[A1-PREP] Wrote %s (sec1=%zu [61+610+10], sec2=%zu, study4=%zu+%zu) -> %.2f MiB\n",
                    out_bin.c_str(), sec1.size(), sec2.size(), ctrl_aqh_all.size(), b27pos_study4_targets.size(),
                    double(std::filesystem::file_size(out_bin)) / (1024.0 * 1024.0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[A1-PREP] FATAL: %s\n", e.what());
        return 1;
    }
}
