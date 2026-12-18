// SPDX-License-Identifier: Apache-2.0
// Offline Standalone Single-Cell Preprocessor (Isolates libhdf5 & zlib strictly out of runtime inference!)
// Ingests GSE178833 (12,304) + GSE194315 (104,395) + GSE160097 (108,414) = 225,113 primary human cells,
// applies byte-exact canonical_genes.tsv serialization + BPE tokenization across 26 EPYC cores,
// and writes a zero-dependency flat binary EGSCBIN1 for 3x Blackhole P150A L1 SRAM + 5x MI50 consumption.
#include "eg_gguf.hpp"
#include "eg_sc_bin.hpp"
#include "eg_tokenizer.hpp"
#include "sc_canonical_serializer.hpp"

#include <dlfcn.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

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

struct MarkerIdx {
    int32_t foxp3 = -1, il2ra = -1, ctla4 = -1, ikzf2 = -1;
    int32_t cd8a = -1, rorc = -1, pdcd1 = -1, tigit = -1, tnf = -1;
    int32_t entpd1 = -1, nt5e = -1, adora2a = -1, atic = -1, grk2 = -1;
    int32_t npm1 = -1, hsp90ab1 = -1;

    void init(const eg::ScCanonicalSerializer& sc) {
        foxp3 = sc.canonical_index("FOXP3"); il2ra = sc.canonical_index("IL2RA");
        ctla4 = sc.canonical_index("CTLA4"); ikzf2 = sc.canonical_index("IKZF2");
        cd8a = sc.canonical_index("CD8A");   rorc = sc.canonical_index("RORC");
        pdcd1 = sc.canonical_index("PDCD1"); tigit = sc.canonical_index("TIGIT");
        tnf = sc.canonical_index("TNF");     entpd1 = sc.canonical_index("ENTPD1");
        nt5e = sc.canonical_index("NT5E");   adora2a = sc.canonical_index("ADORA2A");
        atic = sc.canonical_index("ATIC");   grk2 = sc.canonical_index("GRK2");
        if (grk2 < 0) grk2 = sc.canonical_index("ADRBK1");
        npm1 = sc.canonical_index("NPM1");   hsp90ab1 = sc.canonical_index("HSP90AB1");
    }
};

struct DonorRegistry {
    std::unordered_map<std::string, uint16_t> map;
    std::vector<std::string> names;
    uint16_t get(const std::string& d) {
        auto it = map.find(d);
        if (it != map.end()) return it->second;
        uint16_t id = static_cast<uint16_t>(names.size());
        map[d] = id;
        names.push_back(d);
        return id;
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

int32_t resolve_feature_idx(const eg::ScCanonicalSerializer& sc, const std::string& eid, const std::string& sym) {
    if (sym == "ADRBK1") {
        int32_t g = sc.canonical_index("GRK2");
        if (g >= 0) return g;
    }
    return sc.canonical_index_pair(eid, sym);
}

void populate_markers_and_serialize(const std::vector<std::pair<int32_t, double>>& sparse,
                                    const eg::ScCanonicalSerializer& sc,
                                    const MarkerIdx& mk,
                                    eg::CellMeta& m,
                                    std::string& text_out) {
    double total = 0.0;
    for (const auto& kv : sparse) if (kv.second > 0.0) total += kv.second;
    bool cd8a = false, rorc = false, pd1 = false, tigit = false, tnf = false;
    if (total > 0.0) {
        const double inv = 10000.0 / total;
        for (const auto& kv : sparse) {
            const int32_t g = kv.first;
            const float v = static_cast<float>(std::log1p(kv.second * inv));
            if (g == mk.foxp3) m.foxp3 = v;
            else if (g == mk.il2ra) m.il2ra = v;
            else if (g == mk.ctla4) m.ctla4 = v;
            else if (g == mk.ikzf2) m.ikzf2 = v;
            else if (g == mk.cd8a) cd8a = (v > 0.0f);
            else if (g == mk.rorc) rorc = (v > 0.0f);
            else if (g == mk.pdcd1) pd1 = (v > 0.0f);
            else if (g == mk.tigit) tigit = (v > 0.0f);
            else if (g == mk.tnf) { tnf = (v > 0.0f); m.tnf = v; }
            else if (g == mk.entpd1) m.entpd1 = v;
            else if (g == mk.nt5e) m.nt5e = v;
            else if (g == mk.adora2a) m.adora2a = v;
            else if (g == mk.atic) m.atic = v;
            else if (g == mk.grk2) m.grk2 = v;
            else if (g == mk.npm1) m.npm1 = v;
            else if (g == mk.hsp90ab1) m.hsp90ab1 = v;
        }
    }
    m.gate_1a_treg = ((m.foxp3 > 0.0f) && (m.il2ra > 0.0f || m.ctla4 > 0.0f || m.ikzf2 > 0.0f)) ? 1 : 0;
    m.gate_1b_eff  = (cd8a || rorc || pd1 || tigit || tnf) ? 1 : 0;
    m.has_tnf = tnf ? 1 : 0;
    m.has_pd1_tigit = (pd1 && tigit) ? 1 : 0;
    text_out = sc.serialize_canonical_sparse(sparse, 2048);
}

void ingest_gse178833(const std::string& dir, const eg::ScCanonicalSerializer& sc, const MarkerIdx& mk, DonorRegistry& donors,
                      std::vector<eg::CellMeta>& metas, std::vector<std::string>& texts) {
    auto ann_lines = read_gz_lines(dir + "/GSE178833_annotation.csv.gz");
    std::unordered_map<std::string, std::string> bc_sample;
    for (size_t i = 1; i < ann_lines.size(); ++i) {
        const auto& l = ann_lines[i];
        size_t c1 = l.find(',');
        if (c1 == std::string::npos) continue;
        size_t c2 = l.find(',', c1 + 1);
        if (c2 == std::string::npos) continue;
        bc_sample[l.substr(0, c1)] = l.substr(c1 + 1, c2 - c1 - 1);
    }
    auto bcs = read_gz_lines(dir + "/GSE178833_barcodes.tsv.gz");
    auto feats = read_gz_lines(dir + "/GSE178833_features.tsv.gz");
    std::vector<int32_t> feat_to_canon(feats.size(), -1);
    for (size_t i = 0; i < feats.size(); ++i) {
        std::istringstream iss(feats[i]);
        std::string eid, sym, ftype;
        std::getline(iss, eid, '\t'); std::getline(iss, sym, '\t'); std::getline(iss, ftype, '\t');
        if (!ftype.empty() && ftype != "Gene Expression") continue;
        feat_to_canon[i] = resolve_feature_idx(sc, eid, sym);
    }
    const size_t n_cells = bcs.size();
    std::vector<std::vector<std::pair<int32_t, double>>> cols(n_cells);
    gzFile gf = gzopen((dir + "/GSE178833_matrix.mtx.gz").c_str(), "rb");
    if (!gf) throw std::runtime_error("Failed to open GSE178833 matrix.mtx.gz");
    char line[256];
    bool dims_read = false;
    while (gzgets(gf, line, sizeof(line))) {
        if (line[0] == '%') continue;
        if (!dims_read) { dims_read = true; continue; }
        long row = 0, col = 0; double val = 0.0;
        if (std::sscanf(line, "%ld %ld %lf", &row, &col, &val) == 3 && val > 0.0) {
            if (row >= 1 && size_t(row) <= feat_to_canon.size() && col >= 1 && size_t(col) <= n_cells) {
                int32_t cg = feat_to_canon[size_t(row - 1)];
                if (cg >= 0) cols[size_t(col - 1)].emplace_back(cg, val);
            }
        }
    }
    gzclose(gf);

    size_t added = 0;
    for (size_t c = 0; c < n_cells; ++c) {
        auto it = bc_sample.find(bcs[c]);
        if (it == bc_sample.end()) continue;
        const std::string& samp = it->second;
        eg::CellMeta m{};
        m.tissue = eg::T_AQH;
        m.donor_id = donors.get("GSE178833_" + samp);
        if (samp.rfind("b27pos", 0) == 0) m.subcohort = eg::SC_B27POS_AQH;
        else if (samp.rfind("b27neg", 0) == 0) m.subcohort = eg::SC_B27NEG_AQH;
        else m.subcohort = eg::SC_CTRL_AQH;
        std::string txt;
        populate_markers_and_serialize(cols[c], sc, mk, m, txt);
        metas.push_back(m);
        texts.push_back(std::move(txt));
        ++added;
    }
    std::printf("[PREP] GSE178833 loaded: %zu cells\n", added);
    std::fflush(stdout);
}

void ingest_gse194315(const std::string& meta_path, const std::string& dir,
                      const eg::ScCanonicalSerializer& sc, const MarkerIdx& mk, DonorRegistry& donors,
                      std::vector<eg::CellMeta>& metas, std::vector<std::string>& texts) {
    auto meta_lines = read_gz_lines(meta_path);
    struct MetaRec { uint8_t subcohort; uint16_t donor_id; };
    std::unordered_map<std::string, std::unordered_map<std::string, MetaRec>> sample_bcs;
    for (size_t i = 1; i < meta_lines.size(); ++i) {
        std::istringstream iss(meta_lines[i]);
        std::string cellname, samp, run, subj, status, droptype, incl;
        std::getline(iss, cellname, '\t'); std::getline(iss, samp, '\t'); std::getline(iss, run, '\t');
        std::getline(iss, subj, '\t'); std::getline(iss, status, '\t'); std::getline(iss, droptype, '\t');
        std::getline(iss, incl, '\t');
        if (incl != "TRUE" || (status != "AXI" && status != "Healthy")) continue;
        size_t us = cellname.find('_');
        std::string bc = (us != std::string::npos) ? cellname.substr(us + 1) : cellname;
        uint8_t sc_code = (status == "AXI") ? eg::SC_AXI_PBMC : eg::SC_HLTH_PBMC;
        sample_bcs[samp][bc] = {sc_code, donors.get("GSE194315_" + subj)};
    }
    std::vector<std::string> samples;
    for (const auto& kv : sample_bcs) samples.push_back(kv.first);
    std::sort(samples.begin(), samples.end());
    const size_t ns = samples.size();
    std::vector<std::vector<eg::CellMeta>> per_s_meta(ns);
    std::vector<std::vector<std::string>> per_s_txt(ns);

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t si = 0; si < ns; ++si) {
        const auto& samp = samples[si];
        const std::string bc_path = dir + "/" + samp + ".barcodes.tsv.gz";
        const std::string ft_path = dir + "/" + samp + ".features.tsv.gz";
        const std::string mx_path = dir + "/" + samp + ".matrix.mtx.gz";
        if (!std::filesystem::exists(mx_path)) continue;
        auto bcs = read_gz_lines(bc_path);
        const auto& want = sample_bcs.at(samp);
        std::vector<int32_t> col_to_local(bcs.size(), -1);
        std::vector<MetaRec> local_meta;
        for (size_t c = 0; c < bcs.size(); ++c) {
            std::string b = bcs[c];
            auto it = want.find(b);
            if (it == want.end()) {
                size_t dash = b.find('-');
                if (dash != std::string::npos) it = want.find(b.substr(0, dash));
            }
            if (it != want.end()) {
                col_to_local[c] = static_cast<int32_t>(local_meta.size());
                local_meta.push_back(it->second);
            }
        }
        if (local_meta.empty()) continue;
        auto feats = read_gz_lines(ft_path);
        std::vector<int32_t> feat_to_canon(feats.size(), -1);
        for (size_t i = 0; i < feats.size(); ++i) {
            std::istringstream iss(feats[i]);
            std::string eid, sym, ftype;
            std::getline(iss, eid, '\t'); std::getline(iss, sym, '\t'); std::getline(iss, ftype, '\t');
            if (!ftype.empty() && ftype != "Gene Expression") continue;
            feat_to_canon[i] = resolve_feature_idx(sc, eid, sym);
        }
        std::vector<std::vector<std::pair<int32_t, double>>> cols(local_meta.size());
        gzFile gf = gzopen(mx_path.c_str(), "rb");
        if (!gf) continue;
        char line[256];
        bool dims_read = false;
        while (gzgets(gf, line, sizeof(line))) {
            if (line[0] == '%') continue;
            if (!dims_read) { dims_read = true; continue; }
            long row = 0, col = 0; double val = 0.0;
            if (std::sscanf(line, "%ld %ld %lf", &row, &col, &val) == 3 && val > 0.0) {
                if (col >= 1 && size_t(col) <= col_to_local.size()) {
                    int32_t lc = col_to_local[size_t(col - 1)];
                    if (lc >= 0 && row >= 1 && size_t(row) <= feat_to_canon.size()) {
                        int32_t cg = feat_to_canon[size_t(row - 1)];
                        if (cg >= 0) cols[size_t(lc)].emplace_back(cg, val);
                    }
                }
            }
        }
        gzclose(gf);
        per_s_meta[si].resize(local_meta.size());
        per_s_txt[si].resize(local_meta.size());
        for (size_t i = 0; i < local_meta.size(); ++i) {
            eg::CellMeta m{};
            m.subcohort = local_meta[i].subcohort;
            m.tissue = eg::T_PBMC;
            m.donor_id = local_meta[i].donor_id;
            populate_markers_and_serialize(cols[i], sc, mk, m, per_s_txt[si][i]);
            per_s_meta[si][i] = m;
        }
    }
    size_t added = 0;
    for (size_t si = 0; si < ns; ++si) {
        added += per_s_meta[si].size();
        metas.insert(metas.end(), per_s_meta[si].begin(), per_s_meta[si].end());
        for (auto& t : per_s_txt[si]) texts.push_back(std::move(t));
    }
    std::printf("[PREP] GSE194315 loaded: %zu cells\n", added);
    std::fflush(stdout);
}

void ingest_gse160097(const std::string& dir, const Hdf5Api& h5, const eg::ScCanonicalSerializer& sc, const MarkerIdx& mk,
                      DonorRegistry& donors, std::vector<eg::CellMeta>& metas, std::vector<std::string>& texts) {
    std::vector<std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".h5") files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    size_t added = 0;
    for (const auto& fp : files) {
        const std::string fn = std::filesystem::path(fp).filename().string();
        const bool is_sf = (fn.find("_SF_") != std::string::npos);
        std::string donor_tag = "p0";
        size_t pos_p = fn.find("_p");
        if (pos_p != std::string::npos && pos_p + 2 < fn.size()) donor_tag = fn.substr(pos_p + 1, 2);
        const uint8_t sc_code = is_sf ? eg::SC_JIA_SF : eg::SC_JIA_BLOOD;
        const uint8_t tis = is_sf ? eg::T_SF : eg::T_PBMC;
        const uint16_t did = donors.get("GSE160097_" + donor_tag);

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

        std::vector<int32_t> feat_to_canon(gids.size(), -1);
        for (size_t i = 0; i < gids.size(); ++i) {
            feat_to_canon[i] = resolve_feature_idx(sc, gids[i], (i < gnames.size()) ? gnames[i] : "");
        }
        const size_t n_cells = (indptr.size() > 0) ? (indptr.size() - 1) : 0;
        const size_t base = metas.size();
        metas.resize(base + n_cells);
        texts.resize(base + n_cells);
        #pragma omp parallel for schedule(dynamic, 128)
        for (size_t c = 0; c < n_cells; ++c) {
            const int64_t beg = indptr[c], end = indptr[c + 1];
            std::vector<std::pair<int32_t, double>> sparse;
            sparse.reserve(static_cast<size_t>(std::max<int64_t>(0, end - beg)));
            for (int64_t k = beg; k < end; ++k) {
                const int64_t r = indices[size_t(k)];
                const double v = static_cast<double>(data[size_t(k)]);
                if (v > 0.0 && r >= 0 && size_t(r) < feat_to_canon.size()) {
                    int32_t cg = feat_to_canon[size_t(r)];
                    if (cg >= 0) sparse.emplace_back(cg, v);
                }
            }
            eg::CellMeta m{};
            m.subcohort = sc_code;
            m.tissue = tis;
            m.donor_id = did;
            populate_markers_and_serialize(sparse, sc, mk, m, texts[base + c]);
            metas[base + c] = m;
        }
        added += n_cells;
    }
    std::printf("[PREP] GSE160097 loaded: %zu cells across %zu H5 files\n", added, files.size());
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::string text_gguf_path = "upstream/embeddinggemma-biomed-BF16.gguf";
        std::string genes_tsv = "upstream/canonical_genes.tsv";
        std::string gse178833_dir = "geo/gse178833";
        std::string gse194315_meta = "geo/GSE194315_CellMetadata-AS_TotalCiteseq_20220711.tsv.gz";
        std::string gse194315_dir = "geo/gse194315";
        std::string gse160097_dir = "geo/gse160097";
        std::string hdf5_lib;
        std::string out_bin = "/dev/shm/sc_225113_prepped.bin";
        int max_seq_len = 6400;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) text_gguf_path = argv[++i];
            else if (a == "--genes" && i + 1 < argc) genes_tsv = argv[++i];
            else if (a == "--gse178833-dir" && i + 1 < argc) gse178833_dir = argv[++i];
            else if (a == "--gse194315-meta" && i + 1 < argc) gse194315_meta = argv[++i];
            else if (a == "--gse194315-dir" && i + 1 < argc) gse194315_dir = argv[++i];
            else if (a == "--gse160097-dir" && i + 1 < argc) gse160097_dir = argv[++i];
            else if (a == "--hdf5-lib" && i + 1 < argc) hdf5_lib = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_bin = argv[++i];
            else if (a == "--max-seq-len" && i + 1 < argc) max_seq_len = std::stoi(argv[++i]);
        }

        const auto t0 = std::chrono::steady_clock::now();
        eg::ScCanonicalSerializer sc;
        sc.load_canonical_genes(genes_tsv);
        MarkerIdx mk;
        mk.init(sc);
        Hdf5Api h5;
        h5.load(hdf5_lib);

        eg::GgufFile gguf;
        gguf.open(text_gguf_path, true);
        eg::EgTokenizer tok;
        tok.load_from_gguf(gguf);

        DonorRegistry donors;
        std::vector<eg::CellMeta> metas;
        std::vector<std::string> texts;
        metas.reserve(230000);
        texts.reserve(230000);

        ingest_gse178833(gse178833_dir, sc, mk, donors, metas, texts);
        ingest_gse194315(gse194315_meta, gse194315_dir, sc, mk, donors, metas, texts);
        ingest_gse160097(gse160097_dir, h5, sc, mk, donors, metas, texts);

        const size_t n_cells = metas.size();
        // Append the 2 Gate-1C narrative anchors at indices n_cells and n_cells+1
        texts.push_back(
            "task: clustering | query: Regulatory T-cell purinergic adenosine signaling via ENTPD1 CD39 NT5E CD73 "
            "ADORA2A A2A receptor and ATIC AICAR methotrexate-mediated extracellular adenosine immunosuppression");
        texts.push_back(
            "task: clustering | query: Methotrexate folate-depletion ribosomal biogenesis stress nucleophosmin NPM1 "
            "HSP90AB1 heat shock chaperone RPL RPS ribosomal protein translation stress and mucosal hepatotoxicity");
        const size_t n_seqs = texts.size();

        const double t_ing = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[PREP] Ingested %zu cells (%zu donors) in %.1fs; BPE-tokenizing across 26 EPYC cores...\n",
                    n_cells, donors.names.size(), t_ing);

        std::vector<std::vector<int32_t>> all_toks(n_seqs);
        std::atomic<size_t> cursor{0};
        const size_t n_thr = std::min<size_t>(26u, std::max<size_t>(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (size_t w = 0; w < n_thr; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    const size_t beg = cursor.fetch_add(256u);
                    if (beg >= n_seqs) break;
                    const size_t end = std::min(n_seqs, beg + 256u);
                    for (size_t i = beg; i < end; ++i) {
                        all_toks[i] = tok.encode(texts[i], true, true, max_seq_len);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        std::vector<uint32_t> lens(n_cells);
        uint64_t total_toks = 0;
        for (size_t i = 0; i < n_seqs; ++i) {
            if (i < n_cells) lens[i] = static_cast<uint32_t>(all_toks[i].size());
            total_toks += all_toks[i].size();
        }
        std::sort(lens.begin(), lens.end());
        auto pct = [&](double q) { return lens[std::min(lens.size() - 1, static_cast<size_t>(q * double(lens.size() - 1)))]; };
        std::printf("[PREP] Token length stats (N=%zu): min=%u p25=%u p50=%u p75=%u p90=%u p95=%u p99=%u max=%u mean=%.1f total=%llu\n",
                    n_cells, lens.front(), pct(0.25), pct(0.50), pct(0.75), pct(0.90), pct(0.95), pct(0.99),
                    lens.back(), double(total_toks) / double(n_seqs), (unsigned long long)total_toks);

        // Write flat binary EGSCBIN1
        std::vector<uint64_t> seq_offs(n_seqs + 1u, 0u);
        for (size_t i = 0; i < n_seqs; ++i) seq_offs[i + 1] = seq_offs[i] + all_toks[i].size();

        std::vector<uint8_t> donor_blob;
        for (const auto& dn : donors.names) {
            uint32_t l = static_cast<uint32_t>(dn.size());
            const uint8_t* lp = reinterpret_cast<const uint8_t*>(&l);
            donor_blob.insert(donor_blob.end(), lp, lp + 4);
            donor_blob.insert(donor_blob.end(), dn.begin(), dn.end());
        }

        eg::ScBinHeader hdr{};
        std::memcpy(hdr.magic, "EGSCBIN1", 8);
        hdr.n_cells = n_cells;
        hdr.n_seqs = n_seqs;
        hdr.n_donors = donors.names.size();
        hdr.total_tokens = total_toks;
        auto align64 = [](uint64_t v) { return (v + 63u) & ~uint64_t(63u); };
        hdr.off_metas = align64(sizeof(eg::ScBinHeader));
        hdr.off_seq_offs = align64(hdr.off_metas + n_cells * sizeof(eg::CellMeta));
        hdr.off_tokens = align64(hdr.off_seq_offs + (n_seqs + 1u) * sizeof(uint64_t));
        hdr.off_donors = align64(hdr.off_tokens + total_toks * sizeof(int32_t));

        std::ofstream os(out_bin, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot write " + out_bin);
        auto pad_to = [&](uint64_t target) {
            uint64_t cur = static_cast<uint64_t>(os.tellp());
            if (target > cur) {
                std::vector<char> z(static_cast<size_t>(target - cur), 0);
                os.write(z.data(), static_cast<std::streamsize>(z.size()));
            }
        };
        os.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        pad_to(hdr.off_metas);
        os.write(reinterpret_cast<const char*>(metas.data()), static_cast<std::streamsize>(n_cells * sizeof(eg::CellMeta)));
        pad_to(hdr.off_seq_offs);
        os.write(reinterpret_cast<const char*>(seq_offs.data()), static_cast<std::streamsize>((n_seqs + 1u) * sizeof(uint64_t)));
        pad_to(hdr.off_tokens);
        for (size_t i = 0; i < n_seqs; ++i) {
            os.write(reinterpret_cast<const char*>(all_toks[i].data()),
                     static_cast<std::streamsize>(all_toks[i].size() * sizeof(int32_t)));
        }
        pad_to(hdr.off_donors);
        os.write(reinterpret_cast<const char*>(donor_blob.data()), static_cast<std::streamsize>(donor_blob.size()));
        os.close();

        const double t_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[PREP] Wrote %s (%.1f MiB) in %.1fs\n",
                    out_bin.c_str(), double(std::filesystem::file_size(out_bin)) / (1024.0 * 1024.0), t_tot);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
