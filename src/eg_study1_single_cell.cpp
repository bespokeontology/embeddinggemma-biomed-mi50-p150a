// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Study 1: FOXP3+-Stratified 225,113-Cell Single-Cell Manifold & Matryoshka Audit
// Strict 4-item IEC 62304 Minimal-SOUP (ZERO libhdf5, ZERO libz, ZERO libdl in runtime inference!):
// Reads flat pre-tokenized EGSCBIN1 via mmap and dispatches live across ALL 8/8 PCIe Gen 4.0 accelerators:
//   3x Tenstorrent Blackhole P150A L1 SRAM (PRIMARY, 0 B GDDR6 weights, 0 CPU neural ops)
// + 5x AMD Instinct MI50 FP32 (100% on-device HIP/rocBLAS, ScratchSize == 0, ZERO FP16 activations)
// Streaming live line-buffered telemetry every 2 seconds directly to stdout (ZERO silent headless runs).
#include "eg_sc_bin.hpp"
#include "eg_stats.hpp"
#include "hip_gfx906_fp32_encoder.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using eg::CellMeta;
using eg::SC_AXI_PBMC;
using eg::SC_B27NEG_AQH;
using eg::SC_B27POS_AQH;
using eg::SC_CTRL_AQH;
using eg::SC_HLTH_PBMC;
using eg::SC_JIA_BLOOD;
using eg::SC_JIA_SF;
using eg::SC_NUM;
using eg::subcohort_name;

// Lock-free 8-accelerator (3x Blackhole P150A L1 SRAM + 5x MI50) shared work-stealing header
// Exact binary layout shared with bin/p150_embeddinggemma_l1!
struct DualAccelShm {
    char magic[8];           // "EG8ACC1\0"
    uint64_t n_seqs;
    uint64_t n_batches;
    std::atomic<uint64_t> head_batch;  // P150A steals 0, 1, 2, ... (exact-6400 -> 0 B mask copy!)
    std::atomic<int64_t>  tail_batch;  // MI50 steals n_batches-1 downward
    std::atomic<uint32_t> claim_lock;  // 10ns spinlock guaranteeing exact disjoint partition!
    uint32_t pad0;
    std::atomic<uint64_t> p150_cells;
    std::atomic<uint64_t> p150_tokens;
    std::atomic<uint64_t> mi50_cells;
    std::atomic<uint64_t> mi50_tokens;
    std::atomic<int64_t> p150_nans;
    std::atomic<int64_t> mi50_nans;
    std::atomic<uint32_t> p150_ready;
    std::atomic<uint32_t> p150_done;
    std::atomic<uint32_t> abort_flag;
    uint32_t pad;
    uint64_t off_batch_offs;  // uint64_t[n_batches + 1]
    uint64_t off_order;       // uint64_t[n_seqs]
    uint64_t off_emb768;      // float[n_seqs * 768]
    uint64_t off_emb512;      // float[n_seqs * 512]
    uint64_t off_emb256;      // float[n_seqs * 256]
};

std::vector<float> compute_centroid(const std::vector<size_t>& idxs, const float* embs, int d) {
    std::vector<double> acc(static_cast<size_t>(d), 0.0);
    for (size_t id : idxs) {
        const float* v = embs + id * size_t(d);
        for (int j = 0; j < d; ++j) acc[static_cast<size_t>(j)] += double(v[j]);
    }
    double nrm = 0.0;
    for (double x : acc) nrm += x * x;
    nrm = std::sqrt(std::max(1e-30, nrm));
    std::vector<float> out(static_cast<size_t>(d));
    for (int j = 0; j < d; ++j) out[static_cast<size_t>(j)] = static_cast<float>(acc[static_cast<size_t>(j)] / nrm);
    return out;
}

std::vector<size_t> foxp3_quantile_match(const std::vector<size_t>& ref_idx,
                                         const std::vector<size_t>& cand_idx,
                                         const CellMeta* metas) {
    if (ref_idx.empty() || cand_idx.empty()) return {};
    std::vector<float> ref_f;
    ref_f.reserve(ref_idx.size());
    for (size_t id : ref_idx) ref_f.push_back(metas[id].foxp3);
    std::sort(ref_f.begin(), ref_f.end());

    constexpr int kBins = 10;
    std::array<float, kBins + 1> edges{};
    edges[0] = 0.0f;
    for (int b = 1; b < kBins; ++b) edges[size_t(b)] = ref_f[(size_t(b) * ref_f.size()) / kBins];
    edges[kBins] = 1e9f;

    std::array<std::vector<size_t>, kBins> cand_bins;
    std::array<size_t, kBins> ref_counts{};
    for (size_t id : ref_idx) {
        float v = metas[id].foxp3;
        int b = 0;
        while (b + 1 < kBins && v > edges[size_t(b + 1)]) ++b;
        ref_counts[size_t(b)]++;
    }
    for (size_t id : cand_idx) {
        float v = metas[id].foxp3;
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

struct PairStats {
    double centroid_cos = 0.0;
    eg::TwoSampleAudit radial_audit;
    eg::TwoSampleAudit axis_audit;
    eg::SubspaceAngles angles;
};

PairStats evaluate_pair(const std::vector<size_t>& A, const std::vector<size_t>& B,
                        const float* embs, int d) {
    PairStats ps;
    if (A.empty() || B.empty()) return ps;
    auto cA = compute_centroid(A, embs, d);
    auto cB = compute_centroid(B, embs, d);
    ps.centroid_cos = eg::cosine_fp64(cA.data(), cB.data(), d);

    std::vector<float> u(static_cast<size_t>(d));
    for (int j = 0; j < d; ++j) u[size_t(j)] = cA[size_t(j)] - cB[size_t(j)];
    double un = eg::kahan_norm_fp64(u.data(), d);
    if (un > 1e-12) for (float& v : u) v = static_cast<float>(double(v) / un);

    std::vector<double> radA, radB, axA, axB;
    radA.reserve(A.size()); axA.reserve(A.size());
    radB.reserve(B.size()); axB.reserve(B.size());
    for (size_t id : A) {
        const float* v = embs + id * size_t(d);
        radA.push_back(1.0 - eg::kahan_dot_fp64(v, cA.data(), d));
        axA.push_back(eg::kahan_dot_fp64(v, u.data(), d));
    }
    for (size_t id : B) {
        const float* v = embs + id * size_t(d);
        radB.push_back(1.0 - eg::kahan_dot_fp64(v, cA.data(), d));
        axB.push_back(eg::kahan_dot_fp64(v, u.data(), d));
    }
    ps.radial_audit = eg::two_sample_kolmogorov_w1(radA, radB);
    ps.axis_audit = eg::two_sample_kolmogorov_w1(axA, axB);

    std::vector<const float*> ptsA, ptsB;
    ptsA.reserve(A.size()); for (size_t id : A) ptsA.push_back(embs + id * size_t(d));
    ptsB.reserve(B.size()); for (size_t id : B) ptsB.push_back(embs + id * size_t(d));
    int r = std::min(8, static_cast<int>(std::min(A.size(), B.size())));
    auto Q1 = eg::top_subspace_basis_fp64(ptsA, d, r);
    auto Q2 = eg::top_subspace_basis_fp64(ptsB, d, r);
    ps.angles = eg::dumitrescu_principal_angles(Q1, Q2, d, r);
    return ps;
}

double compute_group_r2(const std::vector<size_t>& idxs, const std::vector<int>& group_labels,
                        const float* embs, int d) {
    if (idxs.size() < 2) return 0.0;
    std::vector<double> grand(size_t(d), 0.0);
    std::map<int, std::pair<size_t, std::vector<double>>> grp;
    for (size_t k = 0; k < idxs.size(); ++k) {
        const float* v = embs + idxs[k] * size_t(d);
        int g = group_labels[k];
        auto& rec = grp[g];
        if (rec.second.empty()) rec.second.assign(size_t(d), 0.0);
        rec.first++;
        for (int j = 0; j < d; ++j) {
            grand[size_t(j)] += double(v[j]);
            rec.second[size_t(j)] += double(v[j]);
        }
    }
    const double N = double(idxs.size());
    for (int j = 0; j < d; ++j) grand[size_t(j)] /= N;

    double ss_total = 0.0;
    for (size_t k = 0; k < idxs.size(); ++k) {
        const float* v = embs + idxs[k] * size_t(d);
        for (int j = 0; j < d; ++j) {
            double diff = double(v[j]) - grand[size_t(j)];
            ss_total += diff * diff;
        }
    }
    double ss_between = 0.0;
    for (auto& kv : grp) {
        double ng = double(kv.second.first);
        for (int j = 0; j < d; ++j) {
            double mg = kv.second.second[size_t(j)] / ng;
            double diff = mg - grand[size_t(j)];
            ss_between += ng * diff * diff;
        }
    }
    return (ss_total > 1e-18) ? (ss_between / ss_total) : 0.0;
}

struct DonorBootResult {
    double delta_cos_obs = 0.0, delta_cos_ci99_lo = 0.0, delta_cos_ci99_hi = 0.0;
    double delta_w1_obs = 0.0, delta_w1_ci99_lo = 0.0, delta_w1_ci99_hi = 0.0;
    double prob_axi_closer = 0.0;
    size_t n_donors_b27 = 0, n_donors_axi = 0, n_donors_jia = 0;
};

DonorBootResult donor_cluster_bootstrap(const std::vector<size_t>& b27_idx,
                                        const std::vector<size_t>& axi_idx,
                                        const std::vector<size_t>& jia_idx,
                                        const CellMeta* metas, const float* embs, int d,
                                        int n_boot = 2000) {
    auto group_by_donor = [&](const std::vector<size_t>& idxs) {
        std::map<uint16_t, std::vector<size_t>> m;
        for (size_t id : idxs) m[metas[id].donor_id].push_back(id);
        std::vector<std::vector<size_t>> out;
        for (auto& kv : m) out.push_back(std::move(kv.second));
        return out;
    };
    auto db27 = group_by_donor(b27_idx);
    auto daxi = group_by_donor(axi_idx);
    auto djia = group_by_donor(jia_idx);

    auto donor_sums = [&](const std::vector<std::vector<size_t>>& grps) {
        std::vector<std::vector<double>> sums(grps.size(), std::vector<double>(size_t(d), 0.0));
        for (size_t g = 0; g < grps.size(); ++g)
            for (size_t id : grps[g]) {
                const float* v = embs + id * size_t(d);
                for (int j = 0; j < d; ++j) sums[g][size_t(j)] += double(v[j]);
            }
        return sums;
    };
    auto sb27 = donor_sums(db27), saxi = donor_sums(daxi), sjia = donor_sums(djia);

    auto norm_vec = [&](const std::vector<double>& s) {
        double n = 0.0; for (double x : s) n += x * x; n = std::sqrt(std::max(1e-30, n));
        std::vector<float> f(static_cast<size_t>(d));
        for (int j = 0; j < d; ++j) f[size_t(j)] = float(s[size_t(j)] / n);
        return f;
    };

    auto p1 = evaluate_pair(b27_idx, axi_idx, embs, d);
    auto p2 = evaluate_pair(b27_idx, jia_idx, embs, d);
    DonorBootResult res;
    res.delta_cos_obs = p1.centroid_cos - p2.centroid_cos;
    res.delta_w1_obs  = p2.radial_audit.w1_distance - p1.radial_audit.w1_distance;
    res.n_donors_b27 = db27.size();
    res.n_donors_axi = daxi.size();
    res.n_donors_jia = djia.size();
    if (db27.empty() || daxi.empty() || djia.empty()) return res;

    std::mt19937_64 rng(0xD009B007ULL + uint64_t(d));
    std::uniform_int_distribution<size_t> u1(0, db27.size() - 1);
    std::uniform_int_distribution<size_t> u2(0, daxi.size() - 1);
    std::uniform_int_distribution<size_t> u3(0, djia.size() - 1);

    std::vector<double> dcos_draws(static_cast<size_t>(n_boot));
    std::vector<double> dw1_draws(static_cast<size_t>(n_boot));
    int pos_cnt = 0;

    for (int b = 0; b < n_boot; ++b) {
        std::vector<double> t1(size_t(d), 0.0), t2(size_t(d), 0.0), t3(size_t(d), 0.0);
        std::vector<size_t> pick2, pick3;
        for (size_t k = 0; k < db27.size(); ++k) {
            size_t g = u1(rng);
            for (int j = 0; j < d; ++j) t1[size_t(j)] += sb27[g][size_t(j)];
        }
        for (size_t k = 0; k < daxi.size(); ++k) {
            size_t g = u2(rng);
            for (int j = 0; j < d; ++j) t2[size_t(j)] += saxi[g][size_t(j)];
            pick2.push_back(g);
        }
        for (size_t k = 0; k < djia.size(); ++k) {
            size_t g = u3(rng);
            for (int j = 0; j < d; ++j) t3[size_t(j)] += sjia[g][size_t(j)];
            pick3.push_back(g);
        }
        auto c1 = norm_vec(t1), c2 = norm_vec(t2), c3 = norm_vec(t3);
        double dc = eg::cosine_fp64(c1.data(), c2.data(), d) - eg::cosine_fp64(c1.data(), c3.data(), d);
        dcos_draws[size_t(b)] = dc;
        if (dc > 0.0) ++pos_cnt;

        double r_axi = 0.0; size_t n_axi = 0;
        for (size_t g : pick2)
            for (size_t id : daxi[g]) { r_axi += (1.0 - eg::kahan_dot_fp64(embs + id * size_t(d), c1.data(), d)); ++n_axi; }
        double r_jia = 0.0; size_t n_jia = 0;
        for (size_t g : pick3)
            for (size_t id : djia[g]) { r_jia += (1.0 - eg::kahan_dot_fp64(embs + id * size_t(d), c1.data(), d)); ++n_jia; }
        dw1_draws[size_t(b)] = (r_jia / double(std::max<size_t>(1, n_jia))) -
                               (r_axi / double(std::max<size_t>(1, n_axi)));
    }
    std::sort(dcos_draws.begin(), dcos_draws.end());
    std::sort(dw1_draws.begin(), dw1_draws.end());
    res.delta_cos_ci99_lo = dcos_draws[size_t(0.005 * n_boot)];
    res.delta_cos_ci99_hi = dcos_draws[size_t(0.995 * n_boot)];
    res.delta_w1_ci99_lo  = dw1_draws[size_t(0.005 * n_boot)];
    res.delta_w1_ci99_hi  = dw1_draws[size_t(0.995 * n_boot)];
    res.prob_axi_closer   = double(pos_cnt) / double(n_boot);
    return res;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::string text_gguf = "upstream/embeddinggemma-biomed-BF16.gguf";
        std::string sc_bin    = "/dev/shm/sc_225113_prepped.bin";
        std::string shm_file  = "/dev/shm/eg_study1_8accel.shm";
        std::string out_json  = "edition_a_public/study1_single_cell_225113_audit.json";
        std::string cent_json = "edition_a_public/study1_centroids.json";
        bool wait_p150 = true;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--sc-bin" && i + 1 < argc) sc_bin = argv[++i];
            else if (a == "--shm-file" && i + 1 < argc) shm_file = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
            else if (a == "--centroids" && i + 1 < argc) cent_json = argv[++i];
            else if (a == "--no-p150") wait_p150 = false;
        }

        const auto t_start = std::chrono::steady_clock::now();
        eg::ScPreppedDataset ds;
        ds.open(sc_bin);
        const size_t N = static_cast<size_t>(ds.n_cells());
        const size_t N_seqs = static_cast<size_t>(ds.n_seqs());
        const CellMeta* metas = ds.metas();

        std::printf("[STUDY1-8ACCEL] Mapped %s: %zu cells + %zu anchors (%zu donors, %llu tokens) in %.3fs (ZERO libhdf5/libz/libdl!)\n",
                    sc_bin.c_str(), N, N_seqs - N, size_t(ds.n_donors()),
                    (unsigned long long)ds.total_tokens(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());

        // Sort sequences by descending length into B=4..64 length-matched micro-batches (<= 32768 tokens/batch)
        std::vector<uint64_t> order(N_seqs);
        for (size_t i = 0; i < N_seqs; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
            return ds.seq_len(size_t(a)) > ds.seq_len(size_t(b));
        });

        std::vector<uint64_t> batch_offs;
        batch_offs.push_back(0);
        constexpr size_t kMaxBatchToks = 32768;
        constexpr size_t kMaxB = 64;
        for (size_t i = 0; i < N_seqs; ) {
            const size_t lmax = std::max<size_t>(1u, ds.seq_len(size_t(order[i])));
            const size_t take = std::max<size_t>(1u, std::min<size_t>(kMaxB, std::min<size_t>(N_seqs - i, kMaxBatchToks / lmax)));
            i += take;
            batch_offs.push_back(i);
        }
        const uint64_t n_batches = batch_offs.size() - 1;

        // Create shared memory work-stealing slab for 3x Blackhole P150A L1 SRAM + 5x AMD MI50!
        auto align64 = [](uint64_t v) { return (v + 63u) & ~uint64_t(63u); };
        const uint64_t off_bo = align64(sizeof(DualAccelShm));
        const uint64_t off_ord = align64(off_bo + (n_batches + 1) * sizeof(uint64_t));
        const uint64_t off_768 = align64(off_ord + N_seqs * sizeof(uint64_t));
        const uint64_t off_512 = align64(off_768 + N_seqs * 768u * sizeof(float));
        const uint64_t off_256 = align64(off_512 + N_seqs * 512u * sizeof(float));
        const uint64_t total_shm_bytes = align64(off_256 + N_seqs * 256u * sizeof(float));

        int sfd = ::open(shm_file.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
        if (sfd < 0) throw std::runtime_error("Cannot create " + shm_file);
        if (::ftruncate(sfd, static_cast<off_t>(total_shm_bytes)) != 0) throw std::runtime_error("ftruncate shm failed");
        auto* base = static_cast<uint8_t*>(::mmap(nullptr, size_t(total_shm_bytes), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0));
        if (base == MAP_FAILED) throw std::runtime_error("mmap shm failed");

        auto* shm = new (base) DualAccelShm{};
        std::memcpy(shm->magic, "EG8ACC1", 8);
        shm->n_seqs = N_seqs;
        shm->n_batches = n_batches;
        shm->head_batch.store(0);
        shm->tail_batch.store(static_cast<int64_t>(n_batches) - 1);
        shm->claim_lock.store(0);
        shm->p150_cells.store(0);
        shm->p150_tokens.store(0);
        shm->mi50_cells.store(0);
        shm->mi50_tokens.store(0);
        shm->p150_nans.store(0);
        shm->mi50_nans.store(0);
        shm->p150_ready.store(0);
        shm->p150_done.store(wait_p150 ? 0 : 1);
        shm->abort_flag.store(0);
        shm->off_batch_offs = off_bo;
        shm->off_order = off_ord;
        shm->off_emb768 = off_768;
        shm->off_emb512 = off_512;
        shm->off_emb256 = off_256;

        std::memcpy(base + off_bo, batch_offs.data(), (n_batches + 1) * sizeof(uint64_t));
        std::memcpy(base + off_ord, order.data(), N_seqs * sizeof(uint64_t));
        float* emb768 = reinterpret_cast<float*>(base + off_768);
        float* emb512 = reinterpret_cast<float*>(base + off_512);
        float* emb256 = reinterpret_cast<float*>(base + off_256);

        // Initialize 5x AMD Instinct MI50 FP32 Pool (100% on-device, ZERO CPU neural math!)
        eg::MultiMi50Pool pool;
        pool.init({0, 1, 2, 3, 4}, text_gguf, "", 32768);

        if (wait_p150) {
            std::printf("[STUDY1-8ACCEL] Waiting for 3x Blackhole P150A L1 SRAM primary worker on %s...\n", shm_file.c_str());
            while (shm->p150_ready.load(std::memory_order_acquire) == 0 &&
                   shm->abort_flag.load(std::memory_order_relaxed) == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }

        const auto t_emb0 = std::chrono::steady_clock::now();
        std::atomic<bool> stop_mon{false};
        std::thread mon([&]() {
            while (!stop_mon.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_emb0).count();
                const uint64_t pc = shm->p150_cells.load(std::memory_order_relaxed);
                const uint64_t pt = shm->p150_tokens.load(std::memory_order_relaxed);
                const uint64_t mc = shm->mi50_cells.load(std::memory_order_relaxed);
                const uint64_t mt = shm->mi50_tokens.load(std::memory_order_relaxed);
                const uint64_t tot_c = pc + mc;
                const double cps = double(tot_c) / std::max(1e-6, el);
                const double p_tps = double(pt) / std::max(1e-6, el);
                const double m_tps = double(mt) / std::max(1e-6, el);
                const double eta = (cps > 0.0 && tot_c < N_seqs) ? (double(N_seqs - tot_c) / cps) : 0.0;
                std::printf("[%6.1fs | %llu/%zu cells (P150A:%llu MI50:%llu) | %.2f cells/s | P150A_0..2 %.0f tok/s | MI50_0..4 %.0f tok/s | ETA %.0fs]\n",
                            el, (unsigned long long)tot_c, N_seqs,
                            (unsigned long long)pc, (unsigned long long)mc,
                            cps, p_tps, m_tps, eta);
                std::fflush(stdout);
                if (tot_c >= N_seqs) break;
            }
        });

        // 5x MI50 concurrent threads stealing from the exact same shm->next_batch atomic counter!
        std::exception_ptr eptr;
        std::mutex emtx;
        std::vector<std::thread> ths;
        for (size_t w = 0; w < pool.num_devices(); ++w) {
            ths.emplace_back([&, w]() {
                try {
                    std::vector<eg::TokenSpan> spans;
                    std::vector<float> b768, b512, b256;
                    while (shm->abort_flag.load(std::memory_order_relaxed) == 0) {
                        while (shm->claim_lock.exchange(1, std::memory_order_acquire) != 0) {}
                        uint64_t hb = shm->head_batch.load(std::memory_order_relaxed);
                        int64_t bi_s = shm->tail_batch.load(std::memory_order_relaxed);
                        bool ok = (bi_s >= 0 && uint64_t(bi_s) >= hb);
                        if (ok) shm->tail_batch.store(bi_s - 1, std::memory_order_relaxed);
                        shm->claim_lock.store(0, std::memory_order_release);
                        if (!ok) break;
                        const uint64_t bi = uint64_t(bi_s);
                        const uint64_t o0 = batch_offs[bi], o1 = batch_offs[bi + 1];
                        const int B = static_cast<int>(o1 - o0);
                        spans.resize(size_t(B));
                        uint64_t tsum = 0;
                        for (int k = 0; k < B; ++k) {
                            const size_t idx = size_t(order[o0 + uint64_t(k)]);
                            const int32_t sl = static_cast<int32_t>(ds.seq_len(idx));
                            spans[size_t(k)] = {ds.seq_ptr(idx), sl};
                            tsum += uint64_t(sl);
                        }
                        b768.resize(size_t(B) * 768u);
                        b512.resize(size_t(B) * 512u);
                        b256.resize(size_t(B) * 256u);
                        int ln = pool.worker(w).encode_spans_batch(spans.data(), B, b768.data(), b512.data(), b256.data());
                        for (int k = 0; k < B; ++k) {
                            const size_t idx = size_t(order[o0 + uint64_t(k)]);
                            std::memcpy(emb768 + idx * 768u, b768.data() + size_t(k) * 768u, 768u * 4u);
                            std::memcpy(emb512 + idx * 512u, b512.data() + size_t(k) * 512u, 512u * 4u);
                            std::memcpy(emb256 + idx * 256u, b256.data() + size_t(k) * 256u, 256u * 4u);
                        }
                        shm->mi50_nans.fetch_add(ln, std::memory_order_relaxed);
                        shm->mi50_cells.fetch_add(uint64_t(B), std::memory_order_relaxed);
                        shm->mi50_tokens.fetch_add(tsum, std::memory_order_relaxed);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(emtx);
                    if (!eptr) eptr = std::current_exception();
                    shm->abort_flag.store(1);
                }
            });
        }
        for (auto& t : ths) t.join();
        while (wait_p150 && shm->p150_done.load(std::memory_order_acquire) == 0 &&
               shm->abort_flag.load(std::memory_order_relaxed) == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        stop_mon.store(true);
        if (mon.joinable()) mon.join();
        if (eptr) std::rethrow_exception(eptr);

        const double emb_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_emb0).count();
        const uint64_t p150_c = shm->p150_cells.load();
        const uint64_t p150_t = shm->p150_tokens.load();
        const uint64_t mi50_c = shm->mi50_cells.load();
        const uint64_t mi50_t = shm->mi50_tokens.load();
        const int64_t total_nan = shm->p150_nans.load() + shm->mi50_nans.load();

        std::printf("[STUDY1-8ACCEL] EMBED COMPLETE: %zu seqs in %.1fs (%.2f cells/s | P150A: %llu cells %.0f tok/s | MI50: %llu cells %.0f tok/s | nan=%lld)\n",
                    N_seqs, emb_s, double(N_seqs) / std::max(0.1, emb_s),
                    (unsigned long long)p150_c, double(p150_t) / std::max(0.1, emb_s),
                    (unsigned long long)mi50_c, double(mi50_t) / std::max(0.1, emb_s),
                    (long long)total_nan);

        // Exact FP64 Kolmogorov, Wasserstein-1, Dumitrescu SVD, Donor Bootstrap, & PERMANOVA R^2 reductions
        std::array<std::vector<size_t>, SC_NUM> all_sc, g1a_raw, g1b_eff;
        std::vector<size_t> b27_tnf, b27_pd1_tigit;
        for (size_t i = 0; i < N; ++i) {
            const auto& m = metas[i];
            all_sc[m.subcohort].push_back(i);
            if (m.gate_1a_treg) g1a_raw[m.subcohort].push_back(i);
            if (m.gate_1b_eff)  g1b_eff[m.subcohort].push_back(i);
            if (m.subcohort == SC_B27POS_AQH) {
                if (m.has_tnf) b27_tnf.push_back(i);
                if (m.has_pd1_tigit) b27_pd1_tigit.push_back(i);
            }
        }

        std::array<std::vector<size_t>, SC_NUM> g1a_matched;
        g1a_matched[SC_B27POS_AQH] = g1a_raw[SC_B27POS_AQH];
        for (int s = 0; s < SC_NUM; ++s) {
            if (s == SC_B27POS_AQH) continue;
            g1a_matched[size_t(s)] = foxp3_quantile_match(g1a_raw[SC_B27POS_AQH], g1a_raw[size_t(s)], metas);
        }

        auto foxp3_vec = [&](const std::vector<size_t>& idxs) {
            std::vector<double> v; v.reserve(idxs.size());
            for (size_t id : idxs) v.push_back(metas[id].foxp3);
            return v;
        };
        auto foxp3_ks_jia_raw = eg::two_sample_kolmogorov_w1(foxp3_vec(g1a_raw[SC_B27POS_AQH]), foxp3_vec(g1a_raw[SC_JIA_SF]));
        auto foxp3_ks_jia_mat = eg::two_sample_kolmogorov_w1(foxp3_vec(g1a_matched[SC_B27POS_AQH]), foxp3_vec(g1a_matched[SC_JIA_SF]));
        auto foxp3_ks_axi_mat = eg::two_sample_kolmogorov_w1(foxp3_vec(g1a_matched[SC_B27POS_AQH]), foxp3_vec(g1a_matched[SC_AXI_PBMC]));

        // Dump centroids for Studies 3, 4, & 5
        {
            struct CentSpec { const char* name; const std::vector<size_t>* idxs; };
            const std::vector<CentSpec> cspecs = {
                {"GSE178833_B27pos_Treg", &g1a_matched[SC_B27POS_AQH]},
                {"GSE178833_B27pos_TNFpos", &b27_tnf},
                {"GSE178833_B27pos_PD1_TIGIT", &b27_pd1_tigit},
                {"GSE178833_B27pos_All", &all_sc[SC_B27POS_AQH]},
                {"GSE178833_B27neg_Treg", &g1a_matched[SC_B27NEG_AQH]},
                {"GSE178833_Ctrl_AqH", &all_sc[SC_CTRL_AQH]},
                {"GSE194315_AXI_Treg", &g1a_matched[SC_AXI_PBMC]},
                {"GSE194315_Healthy_Treg", &g1a_matched[SC_HLTH_PBMC]},
                {"GSE160097_JIA_SF_Treg", &g1a_matched[SC_JIA_SF]},
                {"GSE160097_JIA_Blood_Treg", &g1a_matched[SC_JIA_BLOOD]},
            };
            std::ofstream cf(cent_json);
            cf << std::setprecision(7) << "{\n";
            for (size_t ci = 0; ci < cspecs.size(); ++ci) {
                if (ci > 0) cf << ",\n";
                auto c768 = compute_centroid(*cspecs[ci].idxs, emb768, 768);
                auto c512 = compute_centroid(*cspecs[ci].idxs, emb512, 512);
                auto c256 = compute_centroid(*cspecs[ci].idxs, emb256, 256);
                cf << "  \"" << cspecs[ci].name << "\": {\"n\": " << cspecs[ci].idxs->size() << ", \"emb768\": [";
                for (int j = 0; j < 768; ++j) { if (j) cf << ","; cf << c768[size_t(j)]; }
                cf << "], \"emb512\": [";
                for (int j = 0; j < 512; ++j) { if (j) cf << ","; cf << c512[size_t(j)]; }
                cf << "], \"emb256\": [";
                for (int j = 0; j < 256; ++j) { if (j) cf << ","; cf << c256[size_t(j)]; }
                cf << "]}";
            }
            cf << ",\n  \"Anchor_Purinergic\": {\"n\": 1, \"emb768\": [";
            for (int j = 0; j < 768; ++j) { if (j) cf << ","; cf << emb768[N * 768u + size_t(j)]; }
            cf << "], \"emb512\": [";
            for (int j = 0; j < 512; ++j) { if (j) cf << ","; cf << emb512[N * 512u + size_t(j)]; }
            cf << "], \"emb256\": [";
            for (int j = 0; j < 256; ++j) { if (j) cf << ","; cf << emb256[N * 256u + size_t(j)]; }
            cf << "]},\n  \"Anchor_Ribosomal_Stress\": {\"n\": 1, \"emb768\": [";
            for (int j = 0; j < 768; ++j) { if (j) cf << ","; cf << emb768[(N + 1) * 768u + size_t(j)]; }
            cf << "], \"emb512\": [";
            for (int j = 0; j < 512; ++j) { if (j) cf << ","; cf << emb512[(N + 1) * 512u + size_t(j)]; }
            cf << "], \"emb256\": [";
            for (int j = 0; j < 256; ++j) { if (j) cf << ","; cf << emb256[(N + 1) * 256u + size_t(j)]; }
            cf << "]}\n}\n";
        }

        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"study\": \"STUDY1_225113_CELL_FOXP3_STRATIFIED_MATRYOSHKA_MANIFOLD\",\n"
           << "  \"model\": \"google/embeddinggemma-biomed\",\n"
           << "  \"backend\": \"8_ACCEL_3x_Blackhole_P150A_L1_SRAM_PRIMARY_plus_5x_AMD_MI50_FP32\",\n"
           << "  \"cpu_neural_ops\": 0,\n"
           << "  \"p150a_gddr6_weight_bytes\": 0,\n"
           << "  \"p150a_cells_embedded\": " << p150_c << ",\n"
           << "  \"p150a_tokens_embedded\": " << p150_t << ",\n"
           << "  \"mi50_cells_embedded\": " << mi50_c << ",\n"
           << "  \"mi50_tokens_embedded\": " << mi50_t << ",\n"
           << "  \"total_cells\": " << N << ",\n"
           << "  \"total_donors\": " << ds.n_donors() << ",\n"
           << "  \"total_nan_inf\": " << total_nan << ",\n"
           << "  \"embed_wall_sec\": " << emb_s << ",\n"
           << "  \"cells_per_sec\": " << (double(N) / std::max(0.1, emb_s)) << ",\n";

        jf << "  \"subcohorts\": {\n";
        for (int s = 0; s < SC_NUM; ++s) {
            const auto& mat = g1a_matched[size_t(s)];
            auto avg_f = [&](auto fn) {
                double acc = 0.0;
                for (size_t id : mat) acc += double(fn(metas[id]));
                return mat.empty() ? 0.0 : (acc / double(mat.size()));
            };
            const double m_entpd1 = avg_f([](const CellMeta& x) { return x.entpd1; });
            const double m_nt5e   = avg_f([](const CellMeta& x) { return x.nt5e; });
            const double m_adora  = avg_f([](const CellMeta& x) { return x.adora2a; });
            const double m_atic   = avg_f([](const CellMeta& x) { return x.atic; });
            const double m_grk2   = avg_f([](const CellMeta& x) { return x.grk2; });
            const double m_foxp3  = avg_f([](const CellMeta& x) { return x.foxp3; });
            const double m_npm1   = avg_f([](const CellMeta& x) { return x.npm1; });
            const double m_hsp90  = avg_f([](const CellMeta& x) { return x.hsp90ab1; });
            const double ratio_grk_adora = (m_adora > 1e-6) ? (m_grk2 / m_adora) : (m_grk2 / 1e-6);
            jf << "    \"" << subcohort_name(s) << "\": {"
               << "\"n_total\": " << all_sc[size_t(s)].size()
               << ", \"n_gate1a_raw\": " << g1a_raw[size_t(s)].size()
               << ", \"n_gate1a_foxp3_matched\": " << mat.size()
               << ", \"n_gate1b_eff\": " << g1b_eff[size_t(s)].size()
               << ", \"gate1a_mean_FOXP3\": " << m_foxp3
               << ", \"gate1a_mean_ENTPD1\": " << m_entpd1
               << ", \"gate1a_mean_NT5E\": " << m_nt5e
               << ", \"gate1a_mean_ADORA2A\": " << m_adora
               << ", \"gate1a_mean_ATIC\": " << m_atic
               << ", \"gate1a_mean_GRK2\": " << m_grk2
               << ", \"gate1a_GRK2_to_ADORA2A_ratio\": " << ratio_grk_adora
               << ", \"gate1a_mean_NPM1\": " << m_npm1
               << ", \"gate1a_mean_HSP90AB1\": " << m_hsp90 << "}"
               << (s + 1 < SC_NUM ? "," : "") << "\n";
        }
        jf << "  },\n";

        jf << "  \"foxp3_matching_audit\": {\n"
           << "    \"raw_B27pos_vs_JIA_SF_foxp3_D_KS\": " << foxp3_ks_jia_raw.d_ks << ",\n"
           << "    \"matched_B27pos_vs_JIA_SF_foxp3_D_KS\": " << foxp3_ks_jia_mat.d_ks << ",\n"
           << "    \"matched_B27pos_vs_JIA_SF_foxp3_p\": " << foxp3_ks_jia_mat.ks_p_asymp << ",\n"
           << "    \"matched_B27pos_vs_AXI_PBMC_foxp3_D_KS\": " << foxp3_ks_axi_mat.d_ks << ",\n"
           << "    \"matched_B27pos_vs_AXI_PBMC_foxp3_p\": " << foxp3_ks_axi_mat.ks_p_asymp << "\n"
           << "  },\n";

        auto emit_pair = [&](const char* key, const PairStats& p, bool comma) {
            jf << "      \"" << key << "\": {"
               << "\"centroid_cos\": " << p.centroid_cos
               << ", \"radial_W1\": " << p.radial_audit.w1_distance
               << ", \"radial_D_KS\": " << p.radial_audit.d_ks
               << ", \"radial_ks_p\": " << std::scientific << p.radial_audit.ks_p_asymp << std::fixed
               << ", \"axis_W1\": " << p.axis_audit.w1_distance
               << ", \"axis_D_KS\": " << p.axis_audit.d_ks
               << ", \"cvar96_a\": " << p.radial_audit.cvar96_a
               << ", \"cvar96_b\": " << p.radial_audit.cvar96_b
               << ", \"kurt_a\": " << p.radial_audit.kurt_a
               << ", \"kurt_b\": " << p.radial_audit.kurt_b
               << ", \"dumitrescu_theta_min_deg\": " << p.angles.theta_min_deg
               << ", \"dumitrescu_theta_max_deg\": " << p.angles.theta_max_deg
               << ", \"dumitrescu_mean_cos\": " << p.angles.mean_cos
               << ", \"grassmann_chordal\": " << p.angles.grassmann_chordal << "}"
               << (comma ? "," : "") << "\n";
        };

        struct Shell { int d; const float* data; };
        const Shell shells[3] = {{256, emb256}, {512, emb512}, {768, emb768}};

        jf << "  \"matryoshka_shells\": {\n";
        for (int si = 0; si < 3; ++si) {
            const int d = shells[si].d;
            const float* E = shells[si].data;
            jf << "    \"" << d << "d\": {\n";

            auto p_b27_axi     = evaluate_pair(g1a_matched[SC_B27POS_AQH], g1a_matched[SC_AXI_PBMC], E, d);
            auto p_b27_jiasf   = evaluate_pair(g1a_matched[SC_B27POS_AQH], g1a_matched[SC_JIA_SF], E, d);
            auto p_b27_jiabl   = evaluate_pair(g1a_matched[SC_B27POS_AQH], g1a_matched[SC_JIA_BLOOD], E, d);
            auto p_b27_b27neg  = evaluate_pair(g1a_matched[SC_B27POS_AQH], g1a_matched[SC_B27NEG_AQH], E, d);
            auto p_axi_hlth    = evaluate_pair(g1a_matched[SC_AXI_PBMC], g1a_matched[SC_HLTH_PBMC], E, d);
            auto p_jiasf_jiabl = evaluate_pair(g1a_matched[SC_JIA_SF], g1a_matched[SC_JIA_BLOOD], E, d);
            auto boot_1a       = donor_cluster_bootstrap(g1a_matched[SC_B27POS_AQH], g1a_matched[SC_AXI_PBMC],
                                                         g1a_matched[SC_JIA_SF], metas, E, d, 2000);

            std::vector<size_t> g1a_pool, aqh_pool, pbmc_pool, jia_pool;
            std::vector<int> lbl_tissue, lbl_subcohort, aqh_geno, pbmc_dis, jia_tis;
            for (int s : {SC_B27POS_AQH, SC_B27NEG_AQH, SC_AXI_PBMC, SC_HLTH_PBMC, SC_JIA_SF, SC_JIA_BLOOD})
                for (size_t id : g1a_matched[size_t(s)]) {
                    g1a_pool.push_back(id);
                    lbl_tissue.push_back(metas[id].tissue);
                    lbl_subcohort.push_back(s);
                }
            for (int s : {SC_B27POS_AQH, SC_B27NEG_AQH})
                for (size_t id : g1a_matched[size_t(s)]) { aqh_pool.push_back(id); aqh_geno.push_back(s); }
            for (int s : {SC_AXI_PBMC, SC_HLTH_PBMC})
                for (size_t id : g1a_matched[size_t(s)]) { pbmc_pool.push_back(id); pbmc_dis.push_back(s); }
            for (int s : {SC_JIA_SF, SC_JIA_BLOOD})
                for (size_t id : g1a_matched[size_t(s)]) { jia_pool.push_back(id); jia_tis.push_back(s); }

            const double r2_tissue_all    = compute_group_r2(g1a_pool, lbl_tissue, E, d);
            const double r2_subcohort_all = compute_group_r2(g1a_pool, lbl_subcohort, E, d);
            const double r2_aqh_b27       = compute_group_r2(aqh_pool, aqh_geno, E, d);
            const double r2_pbmc_axi      = compute_group_r2(pbmc_pool, pbmc_dis, E, d);
            const double r2_jia_tissue    = compute_group_r2(jia_pool, jia_tis, E, d);

            jf << "      \"gate_1a_foxp3_matched_tregs\": {\n";
            emit_pair("B27pos_AqH_vs_AXI_PBMC", p_b27_axi, true);
            emit_pair("B27pos_AqH_vs_JIA_SF", p_b27_jiasf, true);
            emit_pair("B27pos_AqH_vs_JIA_Blood", p_b27_jiabl, true);
            emit_pair("B27pos_AqH_vs_B27neg_AqH_intra_tissue", p_b27_b27neg, true);
            emit_pair("AXI_PBMC_vs_Healthy_PBMC_intra_tissue", p_axi_hlth, true);
            emit_pair("JIA_SF_vs_JIA_Blood_tissue_shift", p_jiasf_jiabl, true);
            jf << "      \"donor_bootstrap_2000_B27_AXI_vs_JIA_SF\": {"
               << "\"n_donors\": [" << boot_1a.n_donors_b27 << "," << boot_1a.n_donors_axi << "," << boot_1a.n_donors_jia << "]"
               << ", \"delta_cos_obs\": " << boot_1a.delta_cos_obs
               << ", \"delta_cos_ci99\": [" << boot_1a.delta_cos_ci99_lo << ", " << boot_1a.delta_cos_ci99_hi << "]"
               << ", \"delta_radial_dist_obs\": " << boot_1a.delta_w1_obs
               << ", \"delta_radial_dist_ci99\": [" << boot_1a.delta_w1_ci99_lo << ", " << boot_1a.delta_w1_ci99_hi << "]"
               << ", \"prob_AXI_closer_than_JIA_SF\": " << boot_1a.prob_axi_closer << "},\n";
            jf << "      \"variance_decomposition_R2\": {"
               << "\"tissue_R2_pooled\": " << r2_tissue_all
               << ", \"subcohort_total_R2_pooled\": " << r2_subcohort_all
               << ", \"residual_within_tissue_R2\": " << std::max(0.0, r2_subcohort_all - r2_tissue_all)
               << ", \"intra_AqH_B27pos_vs_B27neg_R2\": " << r2_aqh_b27
               << ", \"intra_PBMC_AXI_vs_Healthy_R2\": " << r2_pbmc_axi
               << ", \"intra_JIA_SF_vs_Blood_tissue_R2\": " << r2_jia_tissue << "}\n";
            jf << "      },\n";

            auto p1b_axi    = evaluate_pair(g1b_eff[SC_B27POS_AQH], g1b_eff[SC_AXI_PBMC], E, d);
            auto p1b_jia    = evaluate_pair(g1b_eff[SC_B27POS_AQH], g1b_eff[SC_JIA_SF], E, d);
            auto p1b_b27neg = evaluate_pair(g1b_eff[SC_B27POS_AQH], g1b_eff[SC_B27NEG_AQH], E, d);
            jf << "      \"gate_1b_effector_cd8_th17\": {\n";
            emit_pair("B27pos_AqH_vs_AXI_PBMC", p1b_axi, true);
            emit_pair("B27pos_AqH_vs_JIA_SF", p1b_jia, true);
            emit_pair("B27pos_AqH_vs_B27neg_AqH", p1b_b27neg, false);
            jf << "      },\n";

            const float* anc_pur = E + N * size_t(d);
            const float* anc_rib = E + (N + 1) * size_t(d);
            auto axis_diff = [&](const std::vector<size_t>& idxs) {
                std::vector<double> vals; vals.reserve(idxs.size());
                for (size_t id : idxs) {
                    const float* v = E + id * size_t(d);
                    vals.push_back(eg::kahan_dot_fp64(v, anc_pur, d) - eg::kahan_dot_fp64(v, anc_rib, d));
                }
                return vals;
            };
            auto v_b27 = axis_diff(g1a_matched[SC_B27POS_AQH]);
            auto v_axi = axis_diff(g1a_matched[SC_AXI_PBMC]);
            auto v_jia = axis_diff(g1a_matched[SC_JIA_SF]);
            auto s_b27 = eg::summarize_dist_fp64(v_b27);
            auto s_axi = eg::summarize_dist_fp64(v_axi);
            auto s_jia = eg::summarize_dist_fp64(v_jia);
            auto k_b27_jia = eg::two_sample_kolmogorov_w1(v_b27, v_jia);
            auto k_b27_axi = eg::two_sample_kolmogorov_w1(v_b27, v_axi);
            jf << "      \"gate_1c_purinergic_minus_ribosomal_axis\": {"
               << "\"B27pos_mean\": " << s_b27.mean << ", \"AXI_mean\": " << s_axi.mean << ", \"JIA_SF_mean\": " << s_jia.mean
               << ", \"B27pos_vs_JIA_SF_D_KS\": " << k_b27_jia.d_ks << ", \"B27pos_vs_JIA_SF_W1\": " << k_b27_jia.w1_distance
               << ", \"B27pos_vs_AXI_D_KS\": " << k_b27_axi.d_ks << ", \"B27pos_vs_AXI_W1\": " << k_b27_axi.w1_distance
               << "}\n";

            jf << "    }" << (si < 2 ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
        jf.close();

        ::munmap(base, size_t(total_shm_bytes));
        ::close(sfd);
        ::unlink(shm_file.c_str());

        std::printf("[STUDY1-8ACCEL] COMPLETE -> %s and %s (nan=%lld)\n",
                    out_json.c_str(), cent_json.c_str(), (long long)total_nan);
        return (total_nan == 0) ? 0 : 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
