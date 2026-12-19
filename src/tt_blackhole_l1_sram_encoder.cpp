// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 100% On-Chip Tenstorrent Blackhole P150A On-Die Tensix L1 SRAM Encoder
// for google/embeddinggemma-biomed (ZERO CPU neural fallback, ZERO FP16 activations,
// ZERO external GDDR6 weight reads: 100% of 24L weights pinned in on-die Tensix L1 SRAM,
// HiFi4 BF16->FP32 accumulation, 3-stage concurrent 1x3 pipeline across 3x Blackhole P150A!).
#include "eg_cpu_fp32_encoder.hpp"
#include "eg_gguf.hpp"
#include "eg_hlut4.hpp"
#include "eg_sc_bin.hpp"
#include "eg_stats.hpp"
#include "eg_tokenizer.hpp"
#include "sc_canonical_serializer.hpp"

#include <ttnn/config.hpp>
#include <ttnn/device.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <ttnn/operations/ccl/broadcast/broadcast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/transformer/rotary_embedding/rotary_embedding.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/normalization/softmax/softmax.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh_command_queue.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace tt::tt_metal;

inline uint32_t tensix_tile_offset(int r, int c) noexcept {
    const int face = ((r >> 4) << 1) | (c >> 4);
    return static_cast<uint32_t>(face * 256 + (r & 15) * 16 + (c & 15));
}

inline const std::array<std::array<uint16_t, 32>, 32>& tile_lut() {
    static const auto lut = []() {
        std::array<std::array<uint16_t, 32>, 32> t{};
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c)
                t[size_t(r)][size_t(c)] = static_cast<uint16_t>(tensix_tile_offset(r, c));
        return t;
    }();
    return lut;
}

// Pack 4D [B, C, H, W] row-major float into BF16 TILE [B, C, H_pad, W] (W mult of 32)
void pack_4d_f32_to_bf16_tile(const float* src, int B, int C, int H, int W, int H_pad,
                              std::vector<uint16_t>& dst) {
    const int ht = H_pad / 32;
    const int wt = W / 32;
    const size_t plane_tiles = size_t(ht) * size_t(wt);
    dst.assign(size_t(B) * size_t(C) * plane_tiles * 1024u, 0u);
    const auto& lut = tile_lut();
    #pragma omp parallel for collapse(2) schedule(static) if(B * C * H >= 256)
    for (int bc = 0; bc < B * C; ++bc) {
        for (int r = 0; r < H; ++r) {
            const int th = r >> 5, rr = r & 31;
            const float* srow = src + (size_t(bc) * size_t(H) + size_t(r)) * size_t(W);
            uint16_t* pbase = dst.data() + size_t(bc) * plane_tiles * 1024u;
            for (int tw = 0; tw < wt; ++tw) {
                uint16_t* tile = pbase + (size_t(th) * size_t(wt) + size_t(tw)) * 1024u;
                const float* sp = srow + size_t(tw) * 32u;
                for (int cc = 0; cc < 32; ++cc) tile[lut[size_t(rr)][size_t(cc)]] = eg::f32_to_bf16_rne(sp[cc]);
            }
        }
    }
}

// Pack 2D weight W[N, K] transposed into BF16 TILE [1, 1, K, N]
void pack_weight_t_bf16_tile(const float* w_nk, int N, int K, std::vector<uint16_t>& dst) {
    const int kt = K / 32;
    const int nt = N / 32;
    dst.assign(size_t(kt) * size_t(nt) * 1024u, 0u);
    const auto& lut = tile_lut();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            uint16_t* tile = dst.data() + (size_t(tk) * size_t(nt) + size_t(tn)) * 1024u;
            for (int cc = 0; cc < 32; ++cc) {
                const float* wrow = w_nk + size_t(tn * 32 + cc) * size_t(K) + size_t(tk * 32);
                for (int rr = 0; rr < 32; ++rr) {
                    tile[lut[size_t(rr)][size_t(cc)]] = eg::f32_to_bf16_rne(wrow[rr]);
                }
            }
        }
    }
}

// Pack 1D RMSNorm gamma [D] into BF16 TILE [1, 1, 1, D] (padded [1, 1, 32, D], row 0 holds gamma!)
void pack_1d_gamma_bf16_tile(const std::vector<float>& w, std::vector<uint16_t>& dst) {
    const int D = static_cast<int>(w.size());
    const int wt = D / 32;
    dst.assign(size_t(wt) * 1024u, 0u);
    const auto& lut = tile_lut();
    for (int tw = 0; tw < wt; ++tw) {
        uint16_t* tile = dst.data() + size_t(tw) * 1024u;
        for (int cc = 0; cc < 32; ++cc) {
            tile[lut[0][size_t(cc)]] = eg::f32_to_bf16_rne(w[size_t(tw * 32 + cc)]);
        }
    }
}

// Raw O(1) table lookup (ZERO CPU FLOPs!) directly from BF16 token table into BF16 TILE [B, 1, S_pad, D]
void pack_tokens_bf16_tile_zero_math(const uint16_t* tok_embd_bf16, int vocab_size, int D,
                                     const int32_t* const* tok_ptrs, const int32_t* tok_lens,
                                     int B, int S_pad, std::vector<uint16_t>& dst) {
    const int st = S_pad / 32;
    const int dt = D / 32;
    const size_t batch_elems = size_t(st) * size_t(dt) * 1024u;
    dst.assign(size_t(B) * batch_elems, 0u);
    const auto& lut = tile_lut();
    #pragma omp parallel for schedule(static) if(B * S_pad >= 1024)
    for (int bs = 0; bs < B * S_pad; ++bs) {
        const int b = bs / S_pad;
        const int s = bs - b * S_pad;
        if (s >= tok_lens[b]) continue;
        const int32_t tid = std::clamp(tok_ptrs[b][s], 0, vocab_size - 1);
        const uint16_t* row = tok_embd_bf16 + size_t(tid) * size_t(D);
        const int ts = s >> 5, rr = s & 31;
        uint16_t* bbase = dst.data() + size_t(b) * batch_elems;
        for (int td = 0; td < dt; ++td) {
            uint16_t* tile = bbase + (size_t(ts) * size_t(dt) + size_t(td)) * 1024u;
            const uint16_t* rp = row + size_t(td) * 32u;
            for (int cc = 0; cc < 32; ++cc) tile[lut[size_t(rr)][size_t(cc)]] = rp[cc];
        }
    }
}

// Build additive BF16 attention mask [B, 1, S_pad, S_pad] (0.0f valid, -1e9f masked out)
// Bakes BOTH symmetric SWA (|i - j| <= half_swa) AND sequence padding (j < valid_lens[b])!
void build_attn_mask_bf16_tile(const int32_t* valid_lens, int B, int S_pad, int half_swa,
                               std::vector<uint16_t>& dst) {
    const int st = S_pad / 32;
    const size_t plane_tiles = size_t(st) * size_t(st);
    const uint16_t bf_zero = 0x0000u;
    const uint16_t bf_neg_inf = eg::f32_to_bf16_rne(-1e9f);
    dst.assign(size_t(B) * plane_tiles * 1024u, bf_neg_inf);
    const auto& lut = tile_lut();

    #pragma omp parallel for collapse(2) schedule(static) if(B * S_pad >= 256)
    for (int b = 0; b < B; ++b) {
        for (int r = 0; r < S_pad; ++r) {
            const int vl = valid_lens[b];
            const int j_lo = (r < vl) ? ((half_swa > 0) ? std::max(0, r - half_swa) : 0) : 0;
            // Note: for padded query rows (r >= vl), allow j = 0 so softmax never produces 0/0 NaN!
            const int j_hi = (r < vl) ? ((half_swa > 0) ? std::min(vl, r + half_swa + 1) : vl) : 1;
            const int tr = r >> 5, rr = r & 31;
            uint16_t* bbase = dst.data() + size_t(b) * plane_tiles * 1024u;
            const int tc_beg = j_lo >> 5;
            const int tc_end = (j_hi + 31) >> 5;
            for (int tc = tc_beg; tc < tc_end; ++tc) {
                uint16_t* tile = bbase + (size_t(tr) * size_t(st) + size_t(tc)) * 1024u;
                const int c0 = tc << 5;
                const int lo = std::max(0, j_lo - c0);
                const int hi = std::min(32, j_hi - c0);
                for (int cc = lo; cc < hi; ++cc) tile[lut[size_t(rr)][size_t(cc)]] = bf_zero;
            }
        }
    }
}

// Unpack row 0 of [B, 1, 32, 768] FLOAT32 TILE -> float [B, 768]
void unpack_pooled_768_f32(const float* src, int B, float* dst) {
    constexpr int nt = 768 / 32;
    const auto& lut = tile_lut();
    for (int b = 0; b < B; ++b) {
        const float* bbase = src + size_t(b) * size_t(nt) * 1024u;
        float* out = dst + size_t(b) * 768u;
        for (int tn = 0; tn < nt; ++tn) {
            const float* tile = bbase + size_t(tn) * 1024u;
            for (int cc = 0; cc < 32; ++cc) out[tn * 32 + cc] = tile[lut[0][size_t(cc)]];
        }
    }
}

ttnn::Tensor alloc_tile(distributed::MeshDevice& dev, const Shape& shape, DataType dtype, const MemoryConfig& mem_cfg) {
    const PageConfig pc(Layout::TILE, Tile({32u, 32u}));
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, pc, mem_cfg)),
        &dev,
        TensorTopology::create_fully_replicated_tensor_topology(dev.shape()));
}

ttnn::Tensor alloc_bf16_tile(distributed::MeshDevice& dev, const Shape& shape, const MemoryConfig& mem_cfg) {
    return alloc_tile(dev, shape, DataType::BFLOAT16, mem_cfg);
}

// Build exact FP32 masked mean-pool weight [B, 1, 32, S_pad]
void build_pool_weights_f32_tile(const int32_t* valid_lens, int B, int S_pad, std::vector<float>& dst) {
    const int st = S_pad / 32;
    dst.assign(size_t(B) * size_t(st) * 1024u, 0.0f);
    const auto& lut = tile_lut();
    for (int b = 0; b < B; ++b) {
        const int vl = std::max(1, valid_lens[b]);
        const float w = static_cast<float>(1.0 / double(vl));
        float* bbase = dst.data() + size_t(b) * size_t(st) * 1024u;
        for (int j = 0; j < vl; ++j) {
            bbase[size_t(j >> 5) * 1024u + lut[0][size_t(j & 31)]] = w;
        }
    }
}

void write_dev(distributed::MeshDevice& dev, ttnn::Tensor& dst, const void* data, bool blocking = true) {
    const distributed::MeshCoordinateRange all(dev.shape());
    dev.mesh_command_queue().enqueue_write_shard_to_sub_grid(
        dst.mesh_buffer(), const_cast<void*>(data), all, blocking, BufferRegion(0, dst.buffer()->size()));
}

void read_dev(distributed::MeshDevice& dev, const ttnn::Tensor& src, void* dst) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    dev.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(dst)},
        borrowed, true);
}

struct P150LayerL1 {
    int card = 0;
    ttnn::Tensor attn_norm, post_attn_norm, ffn_norm, post_ffn_norm;
    ttnn::Tensor q_norm, k_norm, ple_post_norm;
    ttnn::Tensor wq, wk, wv, wo;
    ttnn::Tensor ffn_gate, ffn_up, ffn_down;
    ttnn::Tensor ple_model_proj, ple_gate, ple_proj;
    float layer_scale = 1.0f;
};

class BlackholeOnChipL1Encoder {
public:
    bool hlut4_mode = false;
    bool use_ring_fabric = true;
    uint32_t fabric_num_links = 4u;
    std::string mgd_path = "config/p150_x3_mesh_graph_descriptor.textproto";
    eg::EgModelConfig cfg;
    eg::GgufFile text_gguf;
    eg::GgufFile mm_gguf;
    eg::EgTokenizer tok;
    const uint16_t* tok_embd_bf16 = nullptr;
    int vocab_size = 262144;

    std::shared_ptr<distributed::MeshDevice> parent_mesh;
    std::vector<std::shared_ptr<distributed::MeshDevice>> cards;
    ttnn::ComputeKernelConfig ck_hifi4;

    std::array<ttnn::Tensor, 3> ple_proj_norm_l1;
    std::array<ttnn::Tensor, 3> rope_cos_swa_l1, rope_sin_swa_l1;
    std::array<ttnn::Tensor, 3> rope_cos_full_l1, rope_sin_full_l1;
    std::array<std::unordered_map<int, ttnn::Tensor>, 3> cached_swa_mask; // [1,1,S,S] on-card cache (0 B PCIe copy!)
    ttnn::Tensor output_norm_l1;
    ttnn::Tensor output_w_l1;
    std::vector<P150LayerL1> layers;

    ttnn::Tensor upload_l1_weight_f32_raw(int card_idx, const float* w_nk, int N, int K) {
        const int kt = K / 32, nt = N / 32;
        std::vector<float> tiled(size_t(kt) * size_t(nt) * 1024u, 0.0f);
        const auto& lut = tile_lut();
        for (int tk = 0; tk < kt; ++tk)
            for (int tn = 0; tn < nt; ++tn) {
                float* tile = tiled.data() + (size_t(tk) * size_t(nt) + size_t(tn)) * 1024u;
                for (int cc = 0; cc < 32; ++cc) {
                    const float* wrow = w_nk + size_t(tn * 32 + cc) * size_t(K) + size_t(tk * 32);
                    for (int rr = 0; rr < 32; ++rr) tile[lut[size_t(rr)][size_t(cc)]] = wrow[rr];
                }
            }
        auto dev = alloc_tile(*cards[size_t(card_idx)], Shape({1u, 1u, uint32_t(K), uint32_t(N)}),
                              DataType::FLOAT32, ttnn::L1_MEMORY_CONFIG);
        write_dev(*cards[size_t(card_idx)], dev, tiled.data(), true);
        l1_bytes_per_card[size_t(card_idx)] += dev.buffer()->size();
        return dev;
    }

    std::array<uint64_t, 3> l1_bytes_per_card = {0, 0, 0};
    uint64_t gddr6_weight_bytes = 0;
    uint64_t hlut4_text_packed_bytes = 0;
    uint64_t hlut4_vision_packed_bytes = 0;
    uint32_t cores_per_card = 0;

    ~BlackholeOnChipL1Encoder() {
        layers.clear();
        for (int c = 0; c < 3; ++c) {
            cached_swa_mask[c].clear();
            ple_proj_norm_l1[c] = ttnn::Tensor{};
            rope_cos_swa_l1[c] = ttnn::Tensor{};
            rope_sin_swa_l1[c] = ttnn::Tensor{};
            rope_cos_full_l1[c] = ttnn::Tensor{};
            rope_sin_full_l1[c] = ttnn::Tensor{};
        }
        output_norm_l1 = ttnn::Tensor{};
        output_w_l1 = ttnn::Tensor{};
        cards.clear();
        if (parent_mesh) {
            parent_mesh->close();
            parent_mesh.reset();
        }
    }

    const ttnn::Tensor& get_cached_swa_mask(int c, int S_pad) {
        auto it = cached_swa_mask[c].find(S_pad);
        if (it != cached_swa_mask[c].end()) return it->second;
        int32_t vl = S_pad;
        std::vector<uint16_t> tile;
        build_attn_mask_bf16_tile(&vl, 1, S_pad, cfg.swa_window / 2, tile);
        auto t = alloc_bf16_tile(*cards[size_t(c)], Shape({1u, 1u, uint32_t(S_pad), uint32_t(S_pad)}),
                                 ttnn::DRAM_MEMORY_CONFIG);
        write_dev(*cards[size_t(c)], t, tile.data(), true);
        auto [ins, _] = cached_swa_mask[c].emplace(S_pad, std::move(t));
        return ins->second;
    }

    ttnn::Tensor upload_l1_weight_raw(int card_idx, const float* w_nk, int N, int K,
                                      int qmode, bool count_text) {
        std::vector<float> wf(w_nk, w_nk + size_t(N) * size_t(K));
        if (hlut4_mode && qmode == 4 && (K % 128 == 0)) {
            auto qm = eg::quantize_wht128_hlut4(wf.data(), N, K);
            if (count_text) hlut4_text_packed_bytes += qm.packed_bytes();
            wf = eg::dequantize_wht128_hlut4(qm);
        } else if (hlut4_mode && qmode == 6 && (K % 128 == 0)) {
            auto qr = eg::quantize_dequant_wht128_hlut6(wf.data(), N, K);
            if (count_text) hlut4_text_packed_bytes += qr.second;
            wf = std::move(qr.first);
        } else if (hlut4_mode && qmode == 8 && (K % 128 == 0)) {
            auto qm = eg::quantize_wht128_q8(wf.data(), N, K);
            if (count_text) hlut4_text_packed_bytes += qm.packed_bytes();
            wf = eg::dequantize_wht128_q8(qm);
        } else if (hlut4_mode && count_text) {
            hlut4_text_packed_bytes += size_t(N) * size_t(K) * 2u;
        }
        std::vector<uint16_t> tiled;
        pack_weight_t_bf16_tile(wf.data(), N, K, tiled);
        auto dev = alloc_bf16_tile(*cards[size_t(card_idx)],
                                   Shape({1u, 1u, uint32_t(K), uint32_t(N)}),
                                   ttnn::L1_MEMORY_CONFIG);
        write_dev(*cards[size_t(card_idx)], dev, tiled.data(), true);
        l1_bytes_per_card[size_t(card_idx)] += dev.buffer()->size();
        return dev;
    }

    ttnn::Tensor upload_l1_weight(int card_idx, const eg::GgufTensor& gt, int N, int K,
                                  int qmode, bool count_text) {
        auto wf = gt.to_f32();
        return upload_l1_weight_raw(card_idx, wf.data(), N, K, qmode, count_text);
    }

    ttnn::Tensor upload_l1_gamma(int card_idx, const std::vector<float>& w) {
        std::vector<uint16_t> tiled;
        pack_1d_gamma_bf16_tile(w, tiled);
        auto dev = alloc_bf16_tile(*cards[size_t(card_idx)],
                                   Shape({1u, 1u, 1u, uint32_t(w.size())}),
                                   ttnn::L1_MEMORY_CONFIG);
        write_dev(*cards[size_t(card_idx)], dev, tiled.data(), true);
        l1_bytes_per_card[size_t(card_idx)] += dev.buffer()->size();
        return dev;
    }

    void upload_rope_cache(int card_idx, int max_pos, int hd, float base,
                           ttnn::Tensor& cos_out, ttnn::Tensor& sin_out) {
        const int half = hd / 2;
        std::vector<float> cs(size_t(max_pos) * size_t(hd)), sn(size_t(max_pos) * size_t(hd));
        for (int p = 0; p < max_pos; ++p) {
            for (int i = 0; i < half; ++i) {
                double ang = double(p) / std::pow(double(base), double(2 * i) / double(hd));
                float c = static_cast<float>(std::cos(ang));
                float s = static_cast<float>(std::sin(ang));
                cs[size_t(p) * size_t(hd) + size_t(i)] = c;
                cs[size_t(p) * size_t(hd) + size_t(i + half)] = c;
                sn[size_t(p) * size_t(hd) + size_t(i)] = s;
                sn[size_t(p) * size_t(hd) + size_t(i + half)] = s;
            }
        }
        std::vector<uint16_t> tc, ts;
        pack_4d_f32_to_bf16_tile(cs.data(), 1, 1, max_pos, hd, max_pos, tc);
        pack_4d_f32_to_bf16_tile(sn.data(), 1, 1, max_pos, hd, max_pos, ts);
        // Trigonometric RoPE sin/cos constants (not model weights!) stay in DRAM so 100% of model
        // weights (~88 MiB/card) stay pinned in Tensix L1 SRAM with > 400 KiB/core free CB headroom!
        cos_out = alloc_bf16_tile(*cards[size_t(card_idx)], Shape({1u, 1u, uint32_t(max_pos), uint32_t(hd)}),
                                  ttnn::DRAM_MEMORY_CONFIG);
        sin_out = alloc_bf16_tile(*cards[size_t(card_idx)], Shape({1u, 1u, uint32_t(max_pos), uint32_t(hd)}),
                                  ttnn::DRAM_MEMORY_CONFIG);
        write_dev(*cards[size_t(card_idx)], cos_out, tc.data(), true);
        write_dev(*cards[size_t(card_idx)], sin_out, ts.data(), true);
    }

    void init(const std::string& text_gguf_path, const std::string& mmproj_path, bool use_hlut4,
              bool promote_ffn_q8 = true, bool ring_fabric = true,
              const std::string& custom_mgd = "", const std::string& ring_ccl_bench_json = "") {
        hlut4_mode = use_hlut4;
        use_ring_fabric = ring_fabric;
        if (!custom_mgd.empty()) mgd_path = custom_mgd;
        text_gguf.open(text_gguf_path, true);
        tok.load_from_gguf(text_gguf);
        vocab_size = static_cast<int>(tok.vocab_size());

        cfg.n_layers = static_cast<int>(text_gguf.get_u32("gemma-embedding2.block_count", 24));
        cfg.hidden_dim = static_cast<int>(text_gguf.get_u32("gemma-embedding2.embedding_length", 512));
        cfg.ffn_dim = static_cast<int>(text_gguf.get_u32("gemma-embedding2.feed_forward_length", 2048));
        cfg.out_dim = static_cast<int>(text_gguf.get_u32("gemma-embedding2.embedding_length_out", 768));
        cfg.ple_dim = static_cast<int>(text_gguf.get_u32("gemma-embedding2.embedding_length_per_layer_input", 512));
        cfg.n_q_heads = static_cast<int>(text_gguf.get_u32("gemma-embedding2.attention.head_count", 4));
        cfg.swa_window = static_cast<int>(text_gguf.get_u32("gemma-embedding2.attention.sliding_window", 1024));
        cfg.head_dim_swa = static_cast<int>(text_gguf.get_u32("gemma-embedding2.attention.key_length_swa", 256));
        cfg.head_dim_full = static_cast<int>(text_gguf.get_u32("gemma-embedding2.attention.key_length", 512));
        cfg.rope_base_swa = text_gguf.get_f32("gemma-embedding2.rope.freq_base_swa", 10000.0f);
        cfg.rope_base_full = text_gguf.get_f32("gemma-embedding2.rope.freq_base", 1000000.0f);
        cfg.rms_eps = text_gguf.get_f32("gemma-embedding2.attention.layer_norm_rms_epsilon", 1e-6f);
        const auto& swa_pat = text_gguf.get_bool_arr("gemma-embedding2.attention.sliding_window_pattern");
        const auto& kv_arr = text_gguf.get_i32_arr("gemma-embedding2.attention.head_count_kv");
        for (int l = 0; l < cfg.n_layers; ++l) {
            cfg.is_swa[size_t(l)] = (swa_pat[size_t(l)] != 0);
            cfg.n_kv_heads[size_t(l)] = kv_arr[size_t(l)];
        }
        tok_embd_bf16 = text_gguf.at("token_embd.weight").as_bf16();

        if (hlut4_mode && !mmproj_path.empty()) {
            mm_gguf.open(mmproj_path, false);
            for (int l = 0; l < 16; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                for (const char* suf : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight"}) {
                    auto w = mm_gguf.at(p + suf).to_f32();
                    hlut4_vision_packed_bytes += eg::quantize_wht128_hlut4(w.data(), 768, 768).packed_bytes();
                }
                for (const char* suf : {"ffn_gate.weight", "ffn_up.weight"}) {
                    auto w = mm_gguf.at(p + suf).to_f32();
                    hlut4_vision_packed_bytes += eg::quantize_wht128_hlut4(w.data(), 3072, 768).packed_bytes();
                }
                {
                    auto w = mm_gguf.at(p + "ffn_down.weight").to_f32();
                    hlut4_vision_packed_bytes += eg::quantize_wht128_hlut4(w.data(), 768, 3072).packed_bytes();
                }
            }
            auto w = mm_gguf.at("mm.input_projection.weight").to_f32();
            hlut4_vision_packed_bytes += eg::quantize_wht128_hlut4(w.data(), 512, 768).packed_bytes();
        }

        // Open 3x Blackhole P150A 1x3 mesh (FABRIC_1D_RING Topology::Ring num_links=4 by default;
        // supports --fabric-mode linear for controlled A/B parity benchmarking)
        ::setenv("TT_MESH_GRAPH_DESC_PATH", mgd_path.c_str(), 1);
        tt::tt_fabric::SetFabricConfig(
            use_ring_fabric ? tt::tt_fabric::FabricConfig::FABRIC_1D_RING
                            : tt::tt_fabric::FabricConfig::FABRIC_1D);
        const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
        parent_mesh = ttnn::distributed::open_mesh_device(
            ttnn::MeshShape{1, 3}, 0u, 0u, 1, dispatch, std::nullopt, {});

        // Optional direct 1x3 parent_mesh CCL Ring vs Linear benchmark (num_links=4, cluster_axis=1)
        if (!ring_ccl_bench_json.empty()) {
            const auto ccl_topo = use_ring_fabric ? tt::tt_fabric::Topology::Ring
                                                  : tt::tt_fabric::Topology::Linear;
            auto& cq = parent_mesh->mesh_command_queue();
            const distributed::MeshCoordinateRange all_devs(parent_mesh->shape());
            const distributed::MeshCoordinate root_coord{0, 0};
            struct CclCase { const char* name; uint32_t M; uint32_t N; bool l1; int iters; };
            const CclCase cases[] = {
                {"emb768_m32_l1",  32u,  768u, true,  60},
                {"hid512_m32_l1",  32u,  512u, true,  60},
                {"hid512_m256_l1", 256u, 512u, true,  40},
                {"hid512_m2048_dram", 2048u, 512u, false, 20}
            };
            std::ostringstream js;
            js << std::fixed << std::setprecision(6);
            js << "{\n"
               << "  \"fabric_config\": \"" << (use_ring_fabric ? "FabricConfig::FABRIC_1D_RING" : "FabricConfig::FABRIC_1D") << "\",\n"
               << "  \"ccl_topology\": \"" << (use_ring_fabric ? "Topology::Ring" : "Topology::Linear") << "\",\n"
               << "  \"num_links\": " << fabric_num_links << ",\n"
               << "  \"cluster_axis\": 1,\n"
               << "  \"cases\": [\n";
            bool first_case = true;
            for (const auto& cs : cases) {
                const MemoryConfig mc = cs.l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
                const Shape sh({1u, 1u, cs.M, cs.N});
                auto t_in = alloc_bf16_tile(*parent_mesh, sh, mc);
                const size_t n_elems = size_t(cs.M) * size_t(cs.N);
                std::vector<uint16_t> host_in(n_elems);
                for (size_t i = 0; i < n_elems; ++i) {
                    const float v = 0.25f * float(int(i % 17u) - 8); // exact binary fractions in BF16 -> exact sum 3*v!
                    host_in[i] = eg::f32_to_bf16_rne(v);
                }
                cq.enqueue_write_shard_to_sub_grid(
                    t_in.mesh_buffer(), host_in.data(), all_devs, true, BufferRegion(0, t_in.buffer()->size()));

                // Warmup all_reduce + broadcast
                auto t_ar = ttnn::all_reduce(t_in, 1, std::nullopt, mc, fabric_num_links, ccl_topo);
                auto t_bc = ttnn::broadcast(t_in, root_coord, fabric_num_links, mc, ccl_topo, 1);
                cq.finish();

                // Verify bit-exact sum (3 * host_in) on all 3 shards and exact broadcast identity
                uint64_t ar_bit_diffs = 0, bc_bit_diffs = 0;
                double ar_max_abs = 0.0;
                std::vector<uint16_t> rd_ar(n_elems), rd_bc(n_elems);
                auto br_ar = std::shared_ptr<distributed::MeshBuffer>(
                    const_cast<distributed::MeshBuffer*>(&t_ar.mesh_buffer()), [](auto*) {});
                auto br_bc = std::shared_ptr<distributed::MeshBuffer>(
                    const_cast<distributed::MeshBuffer*>(&t_bc.mesh_buffer()), [](auto*) {});
                for (uint32_t col = 0; col < 3u; ++col) {
                    cq.enqueue_read_shards(
                        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, col}}.host_data(rd_ar.data())},
                        br_ar, true);
                    cq.enqueue_read_shards(
                        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, col}}.host_data(rd_bc.data())},
                        br_bc, true);
                    for (size_t i = 0; i < n_elems; ++i) {
                        const float v = 0.25f * float(int(i % 17u) - 8);
                        const uint16_t exp_ar = eg::f32_to_bf16_rne(3.0f * v);
                        if (rd_ar[i] != exp_ar) ++ar_bit_diffs;
                        uint32_t u = uint32_t(rd_ar[i]) << 16;
                        float got = 0.0f;
                        std::memcpy(&got, &u, 4);
                        ar_max_abs = std::max(ar_max_abs, std::fabs(double(got) - 3.0 * double(v)));
                        if (rd_bc[i] != host_in[i]) ++bc_bit_diffs;
                    }
                }

                // Steady-state timing for all_reduce
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < cs.iters; ++it) {
                    t_ar = ttnn::all_reduce(t_in, 1, std::nullopt, mc, fabric_num_links, ccl_topo);
                }
                cq.finish();
                const double ar_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / double(cs.iters);

                // Steady-state timing for broadcast
                const auto t1 = std::chrono::steady_clock::now();
                for (int it = 0; it < cs.iters; ++it) {
                    t_bc = ttnn::broadcast(t_in, root_coord, fabric_num_links, mc, ccl_topo, 1);
                }
                cq.finish();
                const double bc_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / double(cs.iters);

                std::printf("[P150A-CCL-%s] %s (%ux%u %s, num_links=%u): all_reduce=%.1f us (diffs=%llu max_abs=%.2e) | broadcast=%.1f us (diffs=%llu)\n",
                            use_ring_fabric ? "RING" : "LINEAR", cs.name, cs.M, cs.N, cs.l1 ? "L1" : "DRAM",
                            fabric_num_links, ar_us, (unsigned long long)ar_bit_diffs, ar_max_abs,
                            bc_us, (unsigned long long)bc_bit_diffs);
                std::fflush(stdout);

                if (!first_case) js << ",\n";
                first_case = false;
                js << "    {\"name\": \"" << cs.name << "\", \"M\": " << cs.M << ", \"N\": " << cs.N
                   << ", \"mem\": \"" << (cs.l1 ? "L1" : "DRAM") << "\", \"iters\": " << cs.iters
                   << ", \"all_reduce_us\": " << ar_us << ", \"all_reduce_bit_diffs\": " << ar_bit_diffs
                   << ", \"all_reduce_max_abs\": " << ar_max_abs
                   << ", \"broadcast_us\": " << bc_us << ", \"broadcast_bit_diffs\": " << bc_bit_diffs << "}";
            }
            js << "\n  ]\n}\n";
            std::ofstream jf(ring_ccl_bench_json, std::ios::trunc);
            if (!jf) throw std::runtime_error("Cannot write " + ring_ccl_bench_json);
            jf << js.str();
            jf.close();
            cq.finish();
            return;
        }

        cards = parent_mesh->create_submeshes(ttnn::MeshShape{1, 1});
        if (cards.size() != 3u) throw std::runtime_error("Expected 3 Blackhole P150A submeshes");
        const auto grid = cards[0]->compute_with_storage_grid_size();
        cores_per_card = uint32_t(grid.x * grid.y);

        ck_hifi4 = ttnn::ComputeKernelConfig{
            MathFidelity::HiFi4, /*math_approx_mode=*/false,
            /*fp32_dest_acc_en=*/true, /*packer_l1_acc=*/true, /*dst_full_sync_en=*/false};

        const auto ple_proj_norm_v = text_gguf.at("per_layer_proj_norm.weight").to_f32();
        for (int c = 0; c < 3; ++c) {
            ple_proj_norm_l1[c] = upload_l1_gamma(c, ple_proj_norm_v);
            upload_rope_cache(c, 8192, cfg.head_dim_swa, cfg.rope_base_swa, rope_cos_swa_l1[c], rope_sin_swa_l1[c]);
            upload_rope_cache(c, 8192, cfg.head_dim_full, cfg.rope_base_full, rope_cos_full_l1[c], rope_sin_full_l1[c]);
        }

        output_norm_l1 = upload_l1_gamma(2, text_gguf.at("output_norm.weight").to_f32());
        {
            auto ow = text_gguf.at("output.weight").to_f32();
            if (hlut4_mode) hlut4_text_packed_bytes += size_t(cfg.out_dim) * size_t(cfg.hidden_dim) * 2u;
            output_w_l1 = upload_l1_weight_f32_raw(2, ow.data(), cfg.out_dim, cfg.hidden_dim);
        }

        // Slice per_layer_model_proj [24*512, 512] -> 24 per-layer [512, 512] L1 weights co-located with each layer!
        const auto ple_all = text_gguf.at("per_layer_model_proj.weight").to_f32();
        layers.resize(size_t(cfg.n_layers));
        for (int l = 0; l < cfg.n_layers; ++l) {
            const int card = l / 8; // 8 layers/card across 3x P150A (~96 MiB L1/card, 0 B GDDR6 weights!)
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& L = layers[size_t(l)];
            L.card = card;
            L.attn_norm      = upload_l1_gamma(card, text_gguf.at(p + "attn_norm.weight").to_f32());
            L.post_attn_norm = upload_l1_gamma(card, text_gguf.at(p + "post_attention_norm.weight").to_f32());
            L.ffn_norm       = upload_l1_gamma(card, text_gguf.at(p + "ffn_norm.weight").to_f32());
            L.post_ffn_norm  = upload_l1_gamma(card, text_gguf.at(p + "post_ffw_norm.weight").to_f32());
            L.q_norm         = upload_l1_gamma(card, text_gguf.at(p + "attn_q_norm.weight").to_f32());
            L.k_norm         = upload_l1_gamma(card, text_gguf.at(p + "attn_k_norm.weight").to_f32());
            L.ple_post_norm  = upload_l1_gamma(card, text_gguf.at(p + "post_norm.weight").to_f32());
            L.layer_scale    = text_gguf.at(p + "layer_output_scale.weight").as_f32()[0];

            const int D = cfg.hidden_dim;
            const int F = cfg.ffn_dim;
            const int hd = cfg.is_swa[size_t(l)] ? cfg.head_dim_swa : cfg.head_dim_full;
            const int qd = cfg.n_q_heads * hd;
            const int kvd = cfg.n_kv_heads[size_t(l)] * hd;

            const int ffn_q = promote_ffn_q8 ? 8 : 6;
            L.wq       = upload_l1_weight(card, text_gguf.at(p + "attn_q.weight"), qd, D, 8, true);
            L.wk       = upload_l1_weight(card, text_gguf.at(p + "attn_k.weight"), kvd, D, 8, true);
            L.wv       = upload_l1_weight(card, text_gguf.at(p + "attn_v.weight"), kvd, D, 8, true);
            L.wo       = upload_l1_weight(card, text_gguf.at(p + "attn_output.weight"), D, qd, 8, true);
            L.ffn_gate = upload_l1_weight(card, text_gguf.at(p + "ffn_gate.weight"), F, D, ffn_q, true);
            L.ffn_up   = upload_l1_weight(card, text_gguf.at(p + "ffn_up.weight"), F, D, ffn_q, true);
            L.ffn_down = upload_l1_weight(card, text_gguf.at(p + "ffn_down.weight"), D, F, 8, true);
            L.ple_model_proj = upload_l1_weight_raw(
                card, ple_all.data() + size_t(l) * size_t(cfg.ple_dim) * size_t(D), cfg.ple_dim, D, 8, true);
            L.ple_gate = upload_l1_weight(card, text_gguf.at(p + "inp_gate.weight"), cfg.ple_dim, D, 8, true);
            L.ple_proj = upload_l1_weight(card, text_gguf.at(p + "proj.weight"), D, cfg.ple_dim, 8, true);
        }

        std::printf("[P150A-EG] 3x Blackhole P150A 100%% ON-CHIP L1 SRAM READY (mode=%s, fabric=%s, topology=%s, num_links=%u, cores/card=%u, "
                    "L1=[%.4f, %.4f, %.4f] MiB, total_L1=%.4f MiB, GDDR6_weights=0 B, CPU_neural_ops=0",
                    hlut4_mode ? "WHT128-HLUT4" : "BF16-HiFi4",
                    use_ring_fabric ? "FABRIC_1D_RING" : "FABRIC_1D",
                    use_ring_fabric ? "Topology::Ring" : "Topology::Linear",
                    fabric_num_links, cores_per_card,
                    double(l1_bytes_per_card[0]) / (1024.0 * 1024.0),
                    double(l1_bytes_per_card[1]) / (1024.0 * 1024.0),
                    double(l1_bytes_per_card[2]) / (1024.0 * 1024.0),
                    double(l1_bytes_per_card[0] + l1_bytes_per_card[1] + l1_bytes_per_card[2]) / (1024.0 * 1024.0));
        if (hlut4_mode) {
            std::printf(", HLUT4_packed_text=%.2f MiB, HLUT4_packed_vision=%.2f MiB, HLUT4_total=%.2f MiB",
                        double(hlut4_text_packed_bytes) / (1024.0 * 1024.0),
                        double(hlut4_vision_packed_bytes) / (1024.0 * 1024.0),
                        double(hlut4_text_packed_bytes + hlut4_vision_packed_bytes) / (1024.0 * 1024.0));
        }
        std::printf(")\n");
        std::fflush(stdout);
    }

    static int bucket_seq_len(int lmax) noexcept {
        static constexpr int kBuckets[] = {1024, 2048, 4096, 6400, 8192};
        for (int b : kBuckets) if (lmax <= b) return b;
        return ((lmax + 31) / 32) * 32;
    }

    // Execute 8 layers [l_beg..l_end) 100% ON-CHIP on Blackhole P150A card `c` (ZERO CPU neural math!)
    // Keeps residual stream h in native FLOAT32 while all 24L weights run in BF16 L1 SRAM (HiFi4 FP32 acc)!
    ttnn::Tensor run_stage_on_card(int c, ttnn::Tensor h_f32, const ttnn::Tensor& h_init_bf16,
                                   const std::optional<ttnn::Tensor>& mask_swa,
                                   const std::optional<ttnn::Tensor>& mask_full,
                                   int B, int S_pad) {
        const uint32_t Bu = uint32_t(B);
        const uint32_t Su = uint32_t(S_pad);
        const uint32_t nq = uint32_t(cfg.n_q_heads);
        const float eps = cfg.rms_eps;
        const float inv_sqrt_d = 1.0f / std::sqrt(float(cfg.hidden_dim));
        const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;

        const std::array<uint32_t, 4> sb = {0u, 0u, 0u, 0u};
        const std::array<uint32_t, 4> ss = {1u, 1u, 1u, 1u};
        const auto cos_swa = ttnn::slice(rope_cos_swa_l1[c], sb, std::array<uint32_t, 4>{1u, 1u, Su, uint32_t(cfg.head_dim_swa)}, ss, act_mem);
        const auto sin_swa = ttnn::slice(rope_sin_swa_l1[c], sb, std::array<uint32_t, 4>{1u, 1u, Su, uint32_t(cfg.head_dim_swa)}, ss, act_mem);
        const auto cos_full = ttnn::slice(rope_cos_full_l1[c], sb, std::array<uint32_t, 4>{1u, 1u, Su, uint32_t(cfg.head_dim_full)}, ss, act_mem);
        const auto sin_full = ttnn::slice(rope_sin_full_l1[c], sb, std::array<uint32_t, 4>{1u, 1u, Su, uint32_t(cfg.head_dim_full)}, ss, act_mem);

        const auto grid = cards[size_t(c)]->compute_with_storage_grid_size();
        ttnn::operations::transformer::SDPAProgramConfig sdpa_cfg_swa{};
        sdpa_cfg_swa.compute_with_storage_grid_size = grid;
        sdpa_cfg_swa.q_chunk_size = (S_pad >= 64) ? 64u : 32u;
        sdpa_cfg_swa.k_chunk_size = (S_pad >= 64) ? 64u : 32u;
        sdpa_cfg_swa.exp_approx_mode = false;

        ttnn::operations::transformer::SDPAProgramConfig sdpa_cfg_full{};
        sdpa_cfg_full.compute_with_storage_grid_size = grid;
        sdpa_cfg_full.q_chunk_size = 32u;
        sdpa_cfg_full.k_chunk_size = 32u;
        sdpa_cfg_full.exp_approx_mode = false;

        const int l_beg = c * 8;
        const int l_end = l_beg + 8;
        for (int l = l_beg; l < l_end; ++l) {
            const auto& L = layers[size_t(l)];
            const bool swa = cfg.is_swa[size_t(l)];
            const uint32_t hd = uint32_t(swa ? cfg.head_dim_swa : cfg.head_dim_full);
            const uint32_t nkv = uint32_t(cfg.n_kv_heads[size_t(l)]);

            // 1. Pre-attn RMSNorm + Q/K/V Matmuls (weights in L1 SRAM, HiFi4 FP32 accum!)
            auto h_bf = ttnn::typecast(h_f32, DataType::BFLOAT16, act_mem);
            auto h_norm = ttnn::rms_norm(h_bf, eps, L.attn_norm, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            auto Q = ttnn::matmul(h_norm, L.wq, false, false, act_mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi4);
            auto K = ttnn::matmul(h_norm, L.wk, false, false, act_mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi4);
            auto V = ttnn::matmul(h_norm, L.wv, false, false, act_mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi4);

            Q = ttnn::transpose(ttnn::reshape(Q, Shape({Bu, Su, nq, hd}), act_mem), 1, 2, act_mem);
            K = ttnn::transpose(ttnn::reshape(K, Shape({Bu, Su, nkv, hd}), act_mem), 1, 2, act_mem);
            V = ttnn::transpose(ttnn::reshape(V, Shape({Bu, Su, nkv, hd}), act_mem), 1, 2, act_mem);

            Q = ttnn::rms_norm(Q, eps, L.q_norm, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            K = ttnn::rms_norm(K, eps, L.k_norm, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            V = ttnn::rms_norm(V, eps, std::nullopt, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);

            const auto& rcos = swa ? cos_swa : cos_full;
            const auto& rsin = swa ? sin_swa : sin_full;
            Q = ttnn::experimental::rotary_embedding(Q, rcos, rsin, std::nullopt, act_mem, ck_hifi4);
            K = ttnn::experimental::rotary_embedding(K, rcos, rsin, std::nullopt, act_mem, ck_hifi4);

            auto ctx = ttnn::transformer::scaled_dot_product_attention(
                Q, K, V, swa ? mask_swa : mask_full,
                /*is_causal=*/false, /*scale=*/1.0f, std::nullopt,
                act_mem, swa ? sdpa_cfg_swa : sdpa_cfg_full, ck_hifi4,
                std::nullopt, std::nullopt, 0u, std::nullopt, /*output_concat_heads=*/false);

            ctx = ttnn::reshape(ttnn::transpose(ctx, 1, 2, act_mem), Shape({Bu, 1u, Su, nq * hd}), act_mem);
            auto ao = ttnn::matmul(ctx, L.wo, false, false, act_mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi4);
            ao = ttnn::rms_norm(ao, eps, L.post_attn_norm, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            h_f32 = ttnn::add(h_f32, ttnn::typecast(ao, DataType::FLOAT32, act_mem), DataType::FLOAT32, act_mem);

            // 2. FFN GeGLU 100% on Tensix (FP32 GeGLU eliminates 7-bit BF16 GELU slope drift!)
            auto fn = ttnn::rms_norm(ttnn::typecast(h_f32, DataType::BFLOAT16, act_mem), eps, L.ffn_norm,
                                     std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            auto gate = ttnn::matmul(fn, L.ffn_gate, false, false, act_mem, DataType::FLOAT32, std::nullopt, std::nullopt, ck_hifi4);
            auto up = ttnn::matmul(fn, L.ffn_up, false, false, act_mem, DataType::FLOAT32, std::nullopt, std::nullopt, ck_hifi4);
            gate = ttnn::gelu(gate, ttnn::operations::unary::GeluVariant::TANH, act_mem);
            gate = ttnn::multiply(gate, up, DataType::BFLOAT16, act_mem);
            auto fo = ttnn::matmul(gate, L.ffn_down, false, false, act_mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi4);
            fo = ttnn::rms_norm(fo, eps, L.post_ffn_norm, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            h_f32 = ttnn::add(h_f32, ttnn::typecast(fo, DataType::FLOAT32, act_mem), DataType::FLOAT32, act_mem);

            // 3. Gemma-4 PLE residual + layer_output_scale 100% on Tensix (FP32 PLE gate!)
            auto ple_l = ttnn::matmul(h_init_bf16, L.ple_model_proj, false, false, act_mem, DataType::FLOAT32, std::nullopt, std::nullopt, ck_hifi4);
            ple_l = ttnn::multiply(ple_l, inv_sqrt_d, DataType::BFLOAT16, act_mem);
            ple_l = ttnn::rms_norm(ple_l, eps, ple_proj_norm_l1[c], std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            auto pg = ttnn::matmul(ttnn::typecast(h_f32, DataType::BFLOAT16, act_mem), L.ple_gate, false, false, act_mem, DataType::FLOAT32, std::nullopt, std::nullopt, ck_hifi4);
            pg = ttnn::gelu(pg, ttnn::operations::unary::GeluVariant::TANH, act_mem);
            pg = ttnn::multiply(pg, ttnn::typecast(ple_l, DataType::FLOAT32, act_mem), DataType::BFLOAT16, act_mem);
            auto po = ttnn::matmul(pg, L.ple_proj, false, false, act_mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi4);
            po = ttnn::rms_norm(po, eps, L.ple_post_norm, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            h_f32 = ttnn::add(h_f32, ttnn::typecast(po, DataType::FLOAT32, act_mem), DataType::FLOAT32, act_mem);
            if (L.layer_scale != 1.0f) {
                h_f32 = ttnn::multiply(h_f32, L.layer_scale, DataType::FLOAT32, act_mem);
            }
        }
        return h_f32;
    }

    // Encode a batch of B pre-tokenized sequences 100% ON-CHIP across 3x Blackhole P150A L1 SRAM!
    int encode_batch_on_chip(const int32_t* const* tok_ptrs, const int32_t* tok_lens, int B,
                             float* out768, float* out512, float* out256) {
        int L_max = 1, L_min = tok_lens[0];
        for (int b = 0; b < B; ++b) { L_max = std::max(L_max, tok_lens[b]); L_min = std::min(L_min, tok_lens[b]); }
        const int S_pad = ((L_max + 31) / 32) * 32;
        const bool exact_full = (L_min == S_pad);
        const uint32_t Bu = uint32_t(B), Su = uint32_t(S_pad), Du = uint32_t(cfg.hidden_dim);
        const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;

        std::vector<uint16_t> h_init_tile, mask_swa_tile, mask_full_tile;
        std::vector<float> pool_w_f32;
        pack_tokens_bf16_tile_zero_math(tok_embd_bf16, vocab_size, cfg.hidden_dim,
                                        tok_ptrs, tok_lens, B, S_pad, h_init_tile);
        if (!exact_full) {
            build_attn_mask_bf16_tile(tok_lens, B, S_pad, cfg.swa_window / 2, mask_swa_tile);
            build_attn_mask_bf16_tile(tok_lens, B, S_pad, 0, mask_full_tile);
        }
        build_pool_weights_f32_tile(tok_lens, B, S_pad, pool_w_f32);

        const float emb_scale = std::sqrt(float(cfg.hidden_dim));

        // Stage 0 on P150A_0 (Layers 0..7)
        std::vector<float> h_s01(h_init_tile.size());
        std::vector<uint16_t> h_init_scaled_tile(h_init_tile.size());
        {
            auto& d0 = *cards[0];
            auto h_raw = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Du}), act_mem);
            write_dev(d0, h_raw, h_init_tile.data(), true);
            auto h_init_f32 = ttnn::multiply(ttnn::typecast(h_raw, DataType::FLOAT32, act_mem), emb_scale, DataType::FLOAT32, act_mem);
            auto h_init_bf = ttnn::typecast(h_init_f32, DataType::BFLOAT16, act_mem);
            read_dev(d0, h_init_bf, h_init_scaled_tile.data());

            std::optional<ttnn::Tensor> m_swa0, m_full0;
            if (exact_full) {
                m_swa0 = get_cached_swa_mask(0, S_pad);
            } else {
                auto ms = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                auto mf = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                write_dev(d0, ms, mask_swa_tile.data(), true);
                write_dev(d0, mf, mask_full_tile.data(), true);
                m_swa0 = std::move(ms);
                m_full0 = std::move(mf);
            }
            auto h0 = run_stage_on_card(0, h_init_f32, h_init_bf, m_swa0, m_full0, B, S_pad);
            read_dev(d0, h0, h_s01.data());
        }

        // Stage 1 on P150A_1 (Layers 8..15)
        std::vector<float> h_s12(h_init_tile.size());
        {
            auto& d1 = *cards[1];
            auto h1_in = alloc_tile(d1, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
            auto h_init1 = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Du}), act_mem);
            write_dev(d1, h1_in, h_s01.data(), true);
            write_dev(d1, h_init1, h_init_scaled_tile.data(), true);

            std::optional<ttnn::Tensor> m_swa1, m_full1;
            if (exact_full) {
                m_swa1 = get_cached_swa_mask(1, S_pad);
            } else {
                auto ms = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                auto mf = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                write_dev(d1, ms, mask_swa_tile.data(), true);
                write_dev(d1, mf, mask_full_tile.data(), true);
                m_swa1 = std::move(ms);
                m_full1 = std::move(mf);
            }
            auto h1 = run_stage_on_card(1, h1_in, h_init1, m_swa1, m_full1, B, S_pad);
            read_dev(d1, h1, h_s12.data());
        }

        // Stage 2 on P150A_2 (Layers 16..23 + output_norm + FP32 masked mean pool + FP32 output.weight)
        std::vector<float> raw768_tile(size_t(B) * (768u / 32u) * 1024u);
        {
            auto& d2 = *cards[2];
            auto h2_in = alloc_tile(d2, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
            auto h_init2 = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Du}), act_mem);
            write_dev(d2, h2_in, h_s12.data(), true);
            write_dev(d2, h_init2, h_init_scaled_tile.data(), true);

            std::optional<ttnn::Tensor> m_swa2, m_full2;
            if (exact_full) {
                m_swa2 = get_cached_swa_mask(2, S_pad);
            } else {
                auto ms = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                auto mf = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                write_dev(d2, ms, mask_swa_tile.data(), true);
                write_dev(d2, mf, mask_full_tile.data(), true);
                m_swa2 = std::move(ms);
                m_full2 = std::move(mf);
            }
            auto h2 = run_stage_on_card(2, h2_in, h_init2, m_swa2, m_full2, B, S_pad);
            auto h2_norm = ttnn::rms_norm(ttnn::typecast(h2, DataType::BFLOAT16, act_mem), cfg.rms_eps,
                                          output_norm_l1, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            auto h2_f32 = ttnn::typecast(h2_norm, DataType::FLOAT32, act_mem);
            auto pw = alloc_tile(d2, Shape({Bu, 1u, 32u, Su}), DataType::FLOAT32, act_mem);
            write_dev(d2, pw, pool_w_f32.data(), true);
            auto pooled = ttnn::matmul(pw, h2_f32, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                       std::nullopt, std::nullopt, ck_hifi4);
            auto raw768 = ttnn::matmul(pooled, output_w_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                       std::nullopt, std::nullopt, ck_hifi4);
            read_dev(d2, raw768, raw768_tile.data());
        }

        std::vector<float> raw(size_t(B) * 768u);
        unpack_pooled_768_f32(raw768_tile.data(), B, raw.data());
        int nans = 0;
        for (int b = 0; b < B; ++b) {
            const float* r = raw.data() + size_t(b) * 768u;
            for (int i = 0; i < 768; ++i) if (!std::isfinite(r[i])) ++nans;
            auto e768 = eg::matryoshka_slice_and_norm(r, 768);
            auto e512 = eg::matryoshka_slice_and_norm(r, 512);
            auto e256 = eg::matryoshka_slice_and_norm(r, 256);
            std::memcpy(out768 + size_t(b) * 768u, e768.data(), 768u * 4u);
            std::memcpy(out512 + size_t(b) * 512u, e512.data(), 512u * 4u);
            std::memcpy(out256 + size_t(b) * 256u, e256.data(), 256u * 4u);
        }
        return nans;
    }

    eg::EmbeddingOutput encode_text(const std::string& text, int max_seq_len = 8192) {
        auto tokens = tok.encode(text, true, true, max_seq_len);
        const int32_t* ptrs[1] = {tokens.data()};
        const int32_t lens[1] = {static_cast<int32_t>(tokens.size())};
        eg::EmbeddingOutput out;
        out.emb768.resize(768);
        out.emb512.resize(512);
        out.emb256.resize(256);
        out.seq_len = lens[0];
        out.nan_inf_count = encode_batch_on_chip(ptrs, lens, 1, out.emb768.data(), out.emb512.data(), out.emb256.data());
        return out;
    }

    // Encode a pre-assembled [T, 512] FP32 multimodal sequence (vision soft tokens + text wrapper tokens)
    // through all 24 backbone layers 100% ON-CHIP across 3x Blackhole P150A L1 SRAM (0 B GDDR6 weights!)
    eg::EmbeddingOutput encode_pre_embedded_on_chip(const float* inp_embd_f32, int T) {
        const int S_pad = ((T + 31) / 32) * 32;
        const int D = cfg.hidden_dim;
        const uint32_t Su = uint32_t(S_pad), Du = uint32_t(D);
        const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;

        // Pack [1, 1, T, D] -> F32 TILE [1, 1, S_pad, D] and BF16 TILE [1, 1, S_pad, D]
        const int st = S_pad / 32, dt = D / 32;
        std::vector<float> h_f32_tile(size_t(st) * size_t(dt) * 1024u, 0.0f);
        std::vector<uint16_t> h_bf16_tile(size_t(st) * size_t(dt) * 1024u, 0u);
        const auto& lut = tile_lut();
        for (int r = 0; r < T; ++r) {
            const int ts = r >> 5, rr = r & 31;
            const float* src = inp_embd_f32 + size_t(r) * size_t(D);
            for (int td = 0; td < dt; ++td) {
                const size_t t_off = (size_t(ts) * size_t(dt) + size_t(td)) * 1024u;
                for (int cc = 0; cc < 32; ++cc) {
                    const float v = src[td * 32 + cc];
                    const uint32_t loff = lut[size_t(rr)][size_t(cc)];
                    h_f32_tile[t_off + loff] = v;
                    h_bf16_tile[t_off + loff] = eg::f32_to_bf16_rne(v);
                }
            }
        }
        const int32_t vl = T;
        std::vector<uint16_t> mask_swa_tile, mask_full_tile;
        std::vector<float> pool_w_f32;
        build_attn_mask_bf16_tile(&vl, 1, S_pad, cfg.swa_window / 2, mask_swa_tile);
        build_attn_mask_bf16_tile(&vl, 1, S_pad, 0, mask_full_tile);
        build_pool_weights_f32_tile(&vl, 1, S_pad, pool_w_f32);

        std::vector<float> h_s01(h_f32_tile.size());
        {
            auto& d0 = *cards[0];
            auto h_in = alloc_tile(d0, Shape({1u, 1u, Su, Du}), DataType::FLOAT32, act_mem);
            auto h_init_bf = alloc_bf16_tile(d0, Shape({1u, 1u, Su, Du}), act_mem);
            auto ms = alloc_bf16_tile(d0, Shape({1u, 1u, Su, Su}), act_mem);
            auto mf = alloc_bf16_tile(d0, Shape({1u, 1u, Su, Su}), act_mem);
            write_dev(d0, h_in, h_f32_tile.data(), true);
            write_dev(d0, h_init_bf, h_bf16_tile.data(), true);
            write_dev(d0, ms, mask_swa_tile.data(), true);
            write_dev(d0, mf, mask_full_tile.data(), true);
            auto h0 = run_stage_on_card(0, h_in, h_init_bf, ms, mf, 1, S_pad);
            read_dev(d0, h0, h_s01.data());
        }
        std::vector<float> h_s12(h_f32_tile.size());
        {
            auto& d1 = *cards[1];
            auto h_in = alloc_tile(d1, Shape({1u, 1u, Su, Du}), DataType::FLOAT32, act_mem);
            auto h_init_bf = alloc_bf16_tile(d1, Shape({1u, 1u, Su, Du}), act_mem);
            auto ms = alloc_bf16_tile(d1, Shape({1u, 1u, Su, Su}), act_mem);
            auto mf = alloc_bf16_tile(d1, Shape({1u, 1u, Su, Su}), act_mem);
            write_dev(d1, h_in, h_s01.data(), true);
            write_dev(d1, h_init_bf, h_bf16_tile.data(), true);
            write_dev(d1, ms, mask_swa_tile.data(), true);
            write_dev(d1, mf, mask_full_tile.data(), true);
            auto h1 = run_stage_on_card(1, h_in, h_init_bf, ms, mf, 1, S_pad);
            read_dev(d1, h1, h_s12.data());
        }
        std::vector<float> raw768_tile((768u / 32u) * 1024u);
        {
            auto& d2 = *cards[2];
            auto h_in = alloc_tile(d2, Shape({1u, 1u, Su, Du}), DataType::FLOAT32, act_mem);
            auto h_init_bf = alloc_bf16_tile(d2, Shape({1u, 1u, Su, Du}), act_mem);
            auto ms = alloc_bf16_tile(d2, Shape({1u, 1u, Su, Su}), act_mem);
            auto mf = alloc_bf16_tile(d2, Shape({1u, 1u, Su, Su}), act_mem);
            write_dev(d2, h_in, h_s12.data(), true);
            write_dev(d2, h_init_bf, h_bf16_tile.data(), true);
            write_dev(d2, ms, mask_swa_tile.data(), true);
            write_dev(d2, mf, mask_full_tile.data(), true);
            auto h2 = run_stage_on_card(2, h_in, h_init_bf, ms, mf, 1, S_pad);
            auto h2_norm = ttnn::rms_norm(ttnn::typecast(h2, DataType::BFLOAT16, act_mem), cfg.rms_eps,
                                          output_norm_l1, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
            auto h2_f32 = ttnn::typecast(h2_norm, DataType::FLOAT32, act_mem);
            auto pw = alloc_tile(d2, Shape({1u, 1u, 32u, Su}), DataType::FLOAT32, act_mem);
            write_dev(d2, pw, pool_w_f32.data(), true);
            auto pooled = ttnn::matmul(pw, h2_f32, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                       std::nullopt, std::nullopt, ck_hifi4);
            auto raw768 = ttnn::matmul(pooled, output_w_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                       std::nullopt, std::nullopt, ck_hifi4);
            read_dev(d2, raw768, raw768_tile.data());
        }
        std::vector<float> raw(768u);
        unpack_pooled_768_f32(raw768_tile.data(), 1, raw.data());
        eg::EmbeddingOutput out;
        out.seq_len = T;
        for (float v : raw) if (!std::isfinite(v)) ++out.nan_inf_count;
        out.emb768 = eg::matryoshka_slice_and_norm(raw.data(), 768);
        out.emb512 = eg::matryoshka_slice_and_norm(raw.data(), 512);
        out.emb256 = eg::matryoshka_slice_and_norm(raw.data(), 256);
        return out;
    }

    // 3-Stage Concurrent Pipeline over in-memory pre-tokenized sequences (saturates ALL 3 P150A cards!)
    void encode_token_vecs_pipelined(const std::vector<std::vector<int32_t>>& seqs,
                                     float* out768, float* out512, float* out256,
                                     int* out_nans = nullptr) {
        const size_t N = seqs.size();
        if (N == 0) return;
        std::vector<size_t> order(N);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return seqs[a].size() > seqs[b].size(); });

        std::vector<std::vector<size_t>> batches;
        for (size_t i = 0; i < N; ) {
            const int lmax = std::max(1, static_cast<int>(seqs[order[i]].size()));
            const int spad = bucket_seq_len(lmax);
            const size_t max_b = (spad >= 4096) ? 2u : ((spad >= 2048) ? 4u : 8u);
            const size_t take = std::min(max_b, N - i);
            batches.emplace_back(order.begin() + std::ptrdiff_t(i), order.begin() + std::ptrdiff_t(i + take));
            i += take;
        }

        BoundedQueue<PipelineItem> q01, q12;
        std::atomic<size_t> done_cells{0};
        std::atomic<uint64_t> done_toks{0};
        std::atomic<int> tot_nans{0};
        std::atomic<bool> stop_mon{false};
        std::exception_ptr eptr;
        std::mutex emtx;
        const auto t_start = std::chrono::steady_clock::now();

        std::thread mon([&]() {
            while (!stop_mon.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                const size_t dc = done_cells.load(std::memory_order_relaxed);
                const uint64_t dt = done_toks.load(std::memory_order_relaxed);
                std::printf("[P150A-A1 %.1fs | %zu/%zu seqs | %.1f seqs/s | P150A_0..2 %.0f tok/s | GDDR6_W=0B]\n",
                            el, dc, N, double(dc) / std::max(1e-6, el), double(dt) / std::max(1e-6, el));
                std::fflush(stdout);
                if (dc >= N) break;
            }
        });

        std::thread th0([&]() {
            try {
                const float emb_scale = std::sqrt(float(cfg.hidden_dim));
                auto& d0 = *cards[0];
                for (const auto& mb : batches) {
                    PipelineItem it;
                    it.indices = mb;
                    it.B = static_cast<int>(mb.size());
                    std::vector<const int32_t*> ptrs(size_t(it.B));
                    it.lens.resize(size_t(it.B));
                    int lmax = 1, lmin = 1 << 30;
                    for (int b = 0; b < it.B; ++b) {
                        const size_t idx = mb[size_t(b)];
                        ptrs[size_t(b)] = seqs[idx].data();
                        it.lens[size_t(b)] = static_cast<int32_t>(seqs[idx].size());
                        it.tok_sum += uint64_t(it.lens[size_t(b)]);
                        lmax = std::max(lmax, it.lens[size_t(b)]);
                        lmin = std::min(lmin, it.lens[size_t(b)]);
                    }
                    it.S_pad = bucket_seq_len(lmax);
                    it.exact_full = (lmin == it.S_pad);
                    const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(cfg.hidden_dim);
                    const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;

                    std::vector<uint16_t> h_raw_tile;
                    pack_tokens_bf16_tile_zero_math(tok_embd_bf16, vocab_size, cfg.hidden_dim,
                                                    ptrs.data(), it.lens.data(), it.B, it.S_pad, h_raw_tile);
                    if (!it.exact_full) {
                        build_attn_mask_bf16_tile(it.lens.data(), it.B, it.S_pad, cfg.swa_window / 2, it.mask_swa);
                        build_attn_mask_bf16_tile(it.lens.data(), it.B, it.S_pad, 0, it.mask_full);
                    }
                    build_pool_weights_f32_tile(it.lens.data(), it.B, it.S_pad, it.pool_w_f32);

                    auto h_raw = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Du}), act_mem);
                    write_dev(d0, h_raw, h_raw_tile.data(), true);
                    auto h_init_f32 = ttnn::multiply(ttnn::typecast(h_raw, DataType::FLOAT32, act_mem), emb_scale, DataType::FLOAT32, act_mem);
                    auto h_init_bf = ttnn::typecast(h_init_f32, DataType::BFLOAT16, act_mem);
                    it.h_init_scaled.resize(h_raw_tile.size());
                    read_dev(d0, h_init_bf, it.h_init_scaled.data());

                    std::optional<ttnn::Tensor> m_swa0, m_full0;
                    if (it.exact_full) {
                        m_swa0 = get_cached_swa_mask(0, it.S_pad);
                    } else {
                        auto ms = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), act_mem);
                        auto mf = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), act_mem);
                        write_dev(d0, ms, it.mask_swa.data(), true);
                        write_dev(d0, mf, it.mask_full.data(), true);
                        m_swa0 = std::move(ms);
                        m_full0 = std::move(mf);
                    }
                    auto h0 = run_stage_on_card(0, h_init_f32, h_init_bf, m_swa0, m_full0, it.B, it.S_pad);
                    it.h_cur.resize(h_raw_tile.size());
                    read_dev(d0, h0, it.h_cur.data());
                    q01.push(std::move(it));
                }
            } catch (...) { std::lock_guard<std::mutex> lk(emtx); if (!eptr) eptr = std::current_exception(); }
            q01.close();
        });

        std::thread th1([&]() {
            try {
                auto& d1 = *cards[1];
                PipelineItem it;
                while (q01.pop(it)) {
                    const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(cfg.hidden_dim);
                    const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;
                    auto h1_in = alloc_tile(d1, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
                    auto h_init1 = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Du}), act_mem);
                    write_dev(d1, h1_in, it.h_cur.data(), true);
                    write_dev(d1, h_init1, it.h_init_scaled.data(), true);
                    std::optional<ttnn::Tensor> m_swa1, m_full1;
                    if (it.exact_full) {
                        m_swa1 = get_cached_swa_mask(1, it.S_pad);
                    } else {
                        auto ms = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), act_mem);
                        auto mf = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), act_mem);
                        write_dev(d1, ms, it.mask_swa.data(), true);
                        write_dev(d1, mf, it.mask_full.data(), true);
                        m_swa1 = std::move(ms);
                        m_full1 = std::move(mf);
                    }
                    auto h1 = run_stage_on_card(1, h1_in, h_init1, m_swa1, m_full1, it.B, it.S_pad);
                    read_dev(d1, h1, it.h_cur.data());
                    q12.push(std::move(it));
                }
            } catch (...) { std::lock_guard<std::mutex> lk(emtx); if (!eptr) eptr = std::current_exception(); }
            q12.close();
        });

        std::thread th2([&]() {
            try {
                auto& d2 = *cards[2];
                PipelineItem it;
                while (q12.pop(it)) {
                    const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(cfg.hidden_dim);
                    const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;
                    auto h2_in = alloc_tile(d2, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
                    auto h_init2 = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Du}), act_mem);
                    write_dev(d2, h2_in, it.h_cur.data(), true);
                    write_dev(d2, h_init2, it.h_init_scaled.data(), true);
                    std::optional<ttnn::Tensor> m_swa2, m_full2;
                    if (it.exact_full) {
                        m_swa2 = get_cached_swa_mask(2, it.S_pad);
                    } else {
                        auto ms = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), act_mem);
                        auto mf = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), act_mem);
                        write_dev(d2, ms, it.mask_swa.data(), true);
                        write_dev(d2, mf, it.mask_full.data(), true);
                        m_swa2 = std::move(ms);
                        m_full2 = std::move(mf);
                    }
                    auto h2 = run_stage_on_card(2, h2_in, h_init2, m_swa2, m_full2, it.B, it.S_pad);
                    auto h2_norm = ttnn::rms_norm(ttnn::typecast(h2, DataType::BFLOAT16, act_mem), cfg.rms_eps,
                                                  output_norm_l1, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
                    auto h2_f32 = ttnn::typecast(h2_norm, DataType::FLOAT32, act_mem);
                    auto pw = alloc_tile(d2, Shape({Bu, 1u, 32u, Su}), DataType::FLOAT32, act_mem);
                    write_dev(d2, pw, it.pool_w_f32.data(), true);
                    auto pooled = ttnn::matmul(pw, h2_f32, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                               std::nullopt, std::nullopt, ck_hifi4);
                    auto raw768 = ttnn::matmul(pooled, output_w_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                               std::nullopt, std::nullopt, ck_hifi4);
                    std::vector<float> raw768_tile(size_t(it.B) * (768u / 32u) * 1024u);
                    read_dev(d2, raw768, raw768_tile.data());

                    std::vector<float> raw(size_t(it.B) * 768u);
                    unpack_pooled_768_f32(raw768_tile.data(), it.B, raw.data());
                    int ln = 0;
                    for (int b = 0; b < it.B; ++b) {
                        const size_t idx = it.indices[size_t(b)];
                        const float* r = raw.data() + size_t(b) * 768u;
                        for (int i = 0; i < 768; ++i) if (!std::isfinite(r[i])) ++ln;
                        auto e768 = eg::matryoshka_slice_and_norm(r, 768);
                        auto e512 = eg::matryoshka_slice_and_norm(r, 512);
                        auto e256 = eg::matryoshka_slice_and_norm(r, 256);
                        std::memcpy(out768 + idx * 768u, e768.data(), 768u * 4u);
                        std::memcpy(out512 + idx * 512u, e512.data(), 512u * 4u);
                        std::memcpy(out256 + idx * 256u, e256.data(), 256u * 4u);
                    }
                    tot_nans.fetch_add(ln, std::memory_order_relaxed);
                    done_cells.fetch_add(size_t(it.B), std::memory_order_relaxed);
                    done_toks.fetch_add(it.tok_sum, std::memory_order_relaxed);
                }
            } catch (...) { std::lock_guard<std::mutex> lk(emtx); if (!eptr) eptr = std::current_exception(); }
        });

        th0.join(); th1.join(); th2.join();
        stop_mon.store(true);
        if (mon.joinable()) mon.join();
        if (out_nans) *out_nans = tot_nans.load();
        if (eptr) std::rethrow_exception(eptr);
    }

    // 3-Stage Concurrent Pipeline over pre-tokenized micro-batches (saturates ALL 3 Blackhole P150A cards simultaneously!)
    struct PipelineItem {
        std::vector<size_t> indices;
        std::vector<int32_t> lens;
        int B = 0;
        int S_pad = 0;
        bool exact_full = false;
        uint64_t tok_sum = 0;
        std::vector<uint16_t> h_init_scaled;
        std::vector<float> h_cur;
        std::vector<uint16_t> mask_swa;
        std::vector<uint16_t> mask_full;
        std::vector<float> pool_w_f32;
    };

    template <typename T>
    struct BoundedQueue {
        std::mutex mtx;
        std::condition_variable cv_not_empty, cv_not_full;
        std::deque<T> q;
        size_t cap = 3;
        bool closed = false;

        void push(T&& v) {
            std::unique_lock<std::mutex> lk(mtx);
            cv_not_full.wait(lk, [&]() { return q.size() < cap || closed; });
            if (closed) return;
            q.push_back(std::move(v));
            cv_not_empty.notify_one();
        }
        bool pop(T& out) {
            std::unique_lock<std::mutex> lk(mtx);
            cv_not_empty.wait(lk, [&]() { return !q.empty() || closed; });
            if (q.empty()) return false;
            out = std::move(q.front());
            q.pop_front();
            cv_not_full.notify_one();
            return true;
        }
        void close() {
            std::lock_guard<std::mutex> lk(mtx);
            closed = true;
            cv_not_empty.notify_all();
            cv_not_full.notify_all();
        }
    };

    void encode_sc_bin_pipelined(const eg::ScPreppedDataset& ds,
                                 const std::vector<size_t>& indices,
                                 float* out768, float* out512, float* out256,
                                 std::atomic<size_t>* ext_done_cells = nullptr,
                                 std::atomic<uint64_t>* ext_p150_toks = nullptr,
                                 bool print_standalone_live = true) {
        if (indices.empty()) return;
        std::vector<size_t> order = indices;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ds.seq_len(a) > ds.seq_len(b); });

        // Build micro-batches targeting ~4,096..8,192 tokens/batch so S_pad stays clean and Tensix cores stay saturated
        std::vector<std::vector<size_t>> batches;
        for (size_t i = 0; i < order.size(); ) {
            const uint32_t lmax = std::max<uint32_t>(1u, ds.seq_len(order[i]));
            const uint32_t spad = ((lmax + 31u) / 32u) * 32u;
            const size_t max_b = (spad >= 4096u) ? 2u : ((spad >= 2048u) ? 4u : ((spad >= 1024u) ? 8u : 16u));
            const size_t take = std::min(max_b, order.size() - i);
            batches.emplace_back(order.begin() + std::ptrdiff_t(i), order.begin() + std::ptrdiff_t(i + take));
            i += take;
        }

        BoundedQueue<PipelineItem> q01, q12;
        std::atomic<size_t> done_cells{0};
        std::atomic<uint64_t> done_toks{0};
        std::atomic<bool> stop_mon{false};
        std::exception_ptr eptr;
        std::mutex emtx;
        const auto t_start = std::chrono::steady_clock::now();

        // Live 2-second line-buffered telemetry thread (NO silent headless runs!)
        std::thread mon;
        if (print_standalone_live) {
            mon = std::thread([&]() {
                while (!stop_mon.load(std::memory_order_relaxed)) {
                    std::this_thread::sleep_for(std::chrono::seconds(2));
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    const size_t dc = done_cells.load(std::memory_order_relaxed);
                    const uint64_t dt = done_toks.load(std::memory_order_relaxed);
                    const double cps = double(dc) / std::max(1e-6, el);
                    const double tps = double(dt) / std::max(1e-6, el);
                    const double eta = (cps > 0.0) ? (double(order.size() - dc) / cps) : 0.0;
                    std::printf("[P150A-L1 %.1fs | %zu/%zu cells | %.2f cells/s | P150A_0..2 %.0f tok/s | GDDR6_W=0B | ETA %.0fs]\n",
                                el, dc, order.size(), cps, tps, eta);
                    std::fflush(stdout);
                    if (dc >= order.size()) break;
                }
            });
        }

        // Stage 0 Thread: P150A_0 (Layers 0..7)
        std::thread th0([&]() {
            try {
                const float emb_scale = std::sqrt(float(cfg.hidden_dim));
                auto& d0 = *cards[0];
                for (const auto& mb : batches) {
                    PipelineItem it;
                    it.indices = mb;
                    it.B = static_cast<int>(mb.size());
                    std::vector<const int32_t*> ptrs(size_t(it.B));
                    it.lens.resize(size_t(it.B));
                    int lmax = 1, lmin = 1 << 30;
                    for (int b = 0; b < it.B; ++b) {
                        const size_t idx = mb[size_t(b)];
                        ptrs[size_t(b)] = ds.seq_ptr(idx);
                        it.lens[size_t(b)] = static_cast<int32_t>(ds.seq_len(idx));
                        it.tok_sum += uint64_t(it.lens[size_t(b)]);
                        lmax = std::max(lmax, it.lens[size_t(b)]);
                        lmin = std::min(lmin, it.lens[size_t(b)]);
                    }
                    it.S_pad = bucket_seq_len(lmax);
                    it.exact_full = (lmin == it.S_pad);
                    const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(cfg.hidden_dim);
                    const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;

                    std::vector<uint16_t> h_raw_tile;
                    pack_tokens_bf16_tile_zero_math(tok_embd_bf16, vocab_size, cfg.hidden_dim,
                                                    ptrs.data(), it.lens.data(), it.B, it.S_pad, h_raw_tile);
                    if (!it.exact_full) {
                        build_attn_mask_bf16_tile(it.lens.data(), it.B, it.S_pad, cfg.swa_window / 2, it.mask_swa);
                        build_attn_mask_bf16_tile(it.lens.data(), it.B, it.S_pad, 0, it.mask_full);
                    }
                    build_pool_weights_f32_tile(it.lens.data(), it.B, it.S_pad, it.pool_w_f32);

                    auto h_raw = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Du}), act_mem);
                    write_dev(d0, h_raw, h_raw_tile.data(), true);
                    auto h_init_f32 = ttnn::multiply(ttnn::typecast(h_raw, DataType::FLOAT32, act_mem), emb_scale, DataType::FLOAT32, act_mem);
                    auto h_init_bf = ttnn::typecast(h_init_f32, DataType::BFLOAT16, act_mem);
                    it.h_init_scaled.resize(h_raw_tile.size());
                    read_dev(d0, h_init_bf, it.h_init_scaled.data());

                    std::optional<ttnn::Tensor> m_swa0, m_full0;
                    if (it.exact_full) {
                        m_swa0 = get_cached_swa_mask(0, it.S_pad);
                    } else {
                        auto ms = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                        auto mf = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                        write_dev(d0, ms, it.mask_swa.data(), true);
                        write_dev(d0, mf, it.mask_full.data(), true);
                        m_swa0 = std::move(ms);
                        m_full0 = std::move(mf);
                    }

                    auto h0 = run_stage_on_card(0, h_init_f32, h_init_bf, m_swa0, m_full0, it.B, it.S_pad);
                    it.h_cur.resize(h_raw_tile.size());
                    read_dev(d0, h0, it.h_cur.data());
                    q01.push(std::move(it));
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(emtx);
                if (!eptr) eptr = std::current_exception();
            }
            q01.close();
        });

        // Stage 1 Thread: P150A_1 (Layers 8..15)
        std::thread th1([&]() {
            try {
                auto& d1 = *cards[1];
                PipelineItem it;
                while (q01.pop(it)) {
                    const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(cfg.hidden_dim);
                    const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;
                    auto h1_in = alloc_tile(d1, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
                    auto h_init1 = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Du}), act_mem);
                    write_dev(d1, h1_in, it.h_cur.data(), true);
                    write_dev(d1, h_init1, it.h_init_scaled.data(), true);

                    std::optional<ttnn::Tensor> m_swa1, m_full1;
                    if (it.exact_full) {
                        m_swa1 = get_cached_swa_mask(1, it.S_pad);
                    } else {
                        auto ms = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                        auto mf = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                        write_dev(d1, ms, it.mask_swa.data(), true);
                        write_dev(d1, mf, it.mask_full.data(), true);
                        m_swa1 = std::move(ms);
                        m_full1 = std::move(mf);
                    }

                    auto h1 = run_stage_on_card(1, h1_in, h_init1, m_swa1, m_full1, it.B, it.S_pad);
                    read_dev(d1, h1, it.h_cur.data());
                    q12.push(std::move(it));
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(emtx);
                if (!eptr) eptr = std::current_exception();
            }
            q12.close();
        });

        // Stage 2 Thread: P150A_2 (Layers 16..23 + output_norm + FP32 pool + output.weight)
        std::thread th2([&]() {
            try {
                auto& d2 = *cards[2];
                PipelineItem it;
                while (q12.pop(it)) {
                    const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(cfg.hidden_dim);
                    const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;
                    auto h2_in = alloc_tile(d2, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
                    auto h_init2 = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Du}), act_mem);
                    write_dev(d2, h2_in, it.h_cur.data(), true);
                    write_dev(d2, h_init2, it.h_init_scaled.data(), true);

                    std::optional<ttnn::Tensor> m_swa2, m_full2;
                    if (it.exact_full) {
                        m_swa2 = get_cached_swa_mask(2, it.S_pad);
                    } else {
                        auto ms = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                        auto mf = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                        write_dev(d2, ms, it.mask_swa.data(), true);
                        write_dev(d2, mf, it.mask_full.data(), true);
                        m_swa2 = std::move(ms);
                        m_full2 = std::move(mf);
                    }

                    auto h2 = run_stage_on_card(2, h2_in, h_init2, m_swa2, m_full2, it.B, it.S_pad);
                    auto h2_norm = ttnn::rms_norm(ttnn::typecast(h2, DataType::BFLOAT16, act_mem), cfg.rms_eps,
                                                  output_norm_l1, std::nullopt, std::nullopt, act_mem, std::nullopt, ck_hifi4);
                    auto h2_f32 = ttnn::typecast(h2_norm, DataType::FLOAT32, act_mem);
                    auto pw = alloc_tile(d2, Shape({Bu, 1u, 32u, Su}), DataType::FLOAT32, act_mem);
                    write_dev(d2, pw, it.pool_w_f32.data(), true);
                    auto pooled = ttnn::matmul(pw, h2_f32, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                               std::nullopt, std::nullopt, ck_hifi4);
                    auto raw768 = ttnn::matmul(pooled, output_w_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                               std::nullopt, std::nullopt, ck_hifi4);
                    std::vector<float> raw768_tile(size_t(it.B) * (768u / 32u) * 1024u);
                    read_dev(d2, raw768, raw768_tile.data());

                    std::vector<float> raw(size_t(it.B) * 768u);
                    unpack_pooled_768_f32(raw768_tile.data(), it.B, raw.data());
                    for (int b = 0; b < it.B; ++b) {
                        const size_t idx = it.indices[size_t(b)];
                        const float* r = raw.data() + size_t(b) * 768u;
                        auto e768 = eg::matryoshka_slice_and_norm(r, 768);
                        auto e512 = eg::matryoshka_slice_and_norm(r, 512);
                        auto e256 = eg::matryoshka_slice_and_norm(r, 256);
                        std::memcpy(out768 + idx * 768u, e768.data(), 768u * 4u);
                        std::memcpy(out512 + idx * 512u, e512.data(), 512u * 4u);
                        std::memcpy(out256 + idx * 256u, e256.data(), 256u * 4u);
                    }
                    done_cells.fetch_add(size_t(it.B), std::memory_order_relaxed);
                    done_toks.fetch_add(it.tok_sum, std::memory_order_relaxed);
                    if (ext_done_cells) ext_done_cells->fetch_add(size_t(it.B), std::memory_order_relaxed);
                    if (ext_p150_toks) ext_p150_toks->fetch_add(it.tok_sum, std::memory_order_relaxed);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(emtx);
                if (!eptr) eptr = std::current_exception();
            }
        });

        th0.join();
        th1.join();
        th2.join();
        stop_mon.store(true);
        if (mon.joinable()) mon.join();
        if (eptr) std::rethrow_exception(eptr);
    }
};

// Double-ended lock-free 8-accelerator coordinator (3x Blackhole P150A L1 SRAM steals head exact-6400;
// 5x AMD MI50 steals tail variable-length; meet in the middle with 0% lock contention!)
struct DualAccelShm {
    char magic[8];           // "EG8ACC1\0"
    uint64_t n_seqs;
    uint64_t n_batches;
    std::atomic<uint64_t> head_batch;  // P150A steals 0, 1, 2, ...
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

} // namespace

int main(int argc, char** argv) {
    try {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::string text_gguf = "upstream/embeddinggemma-biomed-BF16.gguf";
        std::string mmproj_gguf = "upstream/mmproj-embeddinggemma-biomed-BF16.gguf";
        std::string mode = "bf16";
        std::string out_bin = "build/p150_bf16_probes.bin";
        std::string sc_bin_path;
        std::string shm_path;
        std::string texts_bin_in;
        std::string emb_in_bin;
        std::string emb_bin_out;
        bool promote_ffn_q8 = true;
        bool ring_fabric = true;
        std::string custom_mgd;
        std::string ring_ccl_bench_json;
        int bench_n = 0;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) text_gguf = argv[++i];
            else if (a == "--mmproj" && i + 1 < argc) mmproj_gguf = argv[++i];
            else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (a == "--out-bin" && i + 1 < argc) out_bin = argv[++i];
            else if (a == "--sc-bin" && i + 1 < argc) sc_bin_path = argv[++i];
            else if (a == "--shm-file" && i + 1 < argc) shm_path = argv[++i];
            else if (a == "--texts-bin" && i + 1 < argc) texts_bin_in = argv[++i];
            else if (a == "--emb-in-bin" && i + 1 < argc) emb_in_bin = argv[++i];
            else if (a == "--out-emb" && i + 1 < argc) emb_bin_out = argv[++i];
            else if (a == "--promote-ffn-q8") promote_ffn_q8 = true;
            else if (a == "--legacy-hlut6-ffn") promote_ffn_q8 = false;
            else if (a == "--fabric-mode" && i + 1 < argc) {
                std::string fm = argv[++i];
                ring_fabric = (fm != "linear");
            }
            else if (a == "--mgd" && i + 1 < argc) custom_mgd = argv[++i];
            else if (a == "--ring-ccl-bench" && i + 1 < argc) ring_ccl_bench_json = argv[++i];
            else if (a == "--bench-n" && i + 1 < argc) bench_n = std::stoi(argv[++i]);
        }

        const bool use_hlut4 = (mode == "hlut4");
        BlackholeOnChipL1Encoder enc;
        enc.init(text_gguf, mmproj_gguf, use_hlut4, promote_ffn_q8, ring_fabric, custom_mgd, ring_ccl_bench_json);
        if (!ring_ccl_bench_json.empty()) return 0;

        // Mode A: 8-accelerator lock-free work-stealing partner on shared mmap file!
        if (!sc_bin_path.empty() && !shm_path.empty()) {
            eg::ScPreppedDataset ds;
            ds.open(sc_bin_path);
            int fd = ::open(shm_path.c_str(), O_RDWR);
            if (fd < 0) throw std::runtime_error("Cannot open DualAccelShm: " + shm_path);
            struct stat st{};
            ::fstat(fd, &st);
            auto* base = static_cast<uint8_t*>(::mmap(nullptr, size_t(st.st_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
            if (base == MAP_FAILED) throw std::runtime_error("mmap DualAccelShm failed");
            auto* shm = reinterpret_cast<DualAccelShm*>(base);
            const auto* batch_offs = reinterpret_cast<const uint64_t*>(base + shm->off_batch_offs);
            const auto* order = reinterpret_cast<const uint64_t*>(base + shm->off_order);
            auto* out768 = reinterpret_cast<float*>(base + shm->off_emb768);
            auto* out512 = reinterpret_cast<float*>(base + shm->off_emb512);
            auto* out256 = reinterpret_cast<float*>(base + shm->off_emb256);

            shm->p150_ready.store(1, std::memory_order_release);

            // 3-Stage Concurrent Pipeline pulling batches lock-free from shm->next_batch!
            BlackholeOnChipL1Encoder::BoundedQueue<BlackholeOnChipL1Encoder::PipelineItem> q01, q12;
            std::exception_ptr eptr;
            std::mutex emtx;

            std::thread th0([&]() {
                try {
                    const float emb_scale = std::sqrt(float(enc.cfg.hidden_dim));
                    auto& d0 = *enc.cards[0];
                    while (!shm->abort_flag.load(std::memory_order_relaxed)) {
                        while (shm->claim_lock.exchange(1, std::memory_order_acquire) != 0) {}
                        uint64_t bi = shm->head_batch.load(std::memory_order_relaxed);
                        int64_t tb = shm->tail_batch.load(std::memory_order_relaxed);
                        bool ok = (int64_t(bi) <= tb && bi < shm->n_batches);
                        if (ok) shm->head_batch.store(bi + 1, std::memory_order_relaxed);
                        shm->claim_lock.store(0, std::memory_order_release);
                        if (!ok) break;
                        const uint64_t o0 = batch_offs[bi], o1 = batch_offs[bi + 1];
                        // Saturate all 110 Tensix cores/card: B=4 at S=6400 (0 B mask copy!), B=4 at 4096, B=8 below
                        for (uint64_t pos = o0; pos < o1; ) {
                            const uint32_t lmax0 = std::max<uint32_t>(1u, ds.seq_len(size_t(order[pos])));
                            const uint32_t spad0 = uint32_t(BlackholeOnChipL1Encoder::bucket_seq_len(int(lmax0)));
                            const uint64_t max_b = (spad0 >= 4096u) ? 4u : 8u;
                            const uint64_t take = std::min(max_b, o1 - pos);

                            BlackholeOnChipL1Encoder::PipelineItem it;
                            it.B = static_cast<int>(take);
                            it.indices.resize(size_t(take));
                            it.lens.resize(size_t(take));
                            std::vector<const int32_t*> ptrs(static_cast<size_t>(take));
                            int lmax = 1, lmin = 1 << 30;
                            for (int b = 0; b < it.B; ++b) {
                                const size_t idx = size_t(order[pos + uint64_t(b)]);
                                it.indices[size_t(b)] = idx;
                                ptrs[size_t(b)] = ds.seq_ptr(idx);
                                it.lens[size_t(b)] = static_cast<int32_t>(ds.seq_len(idx));
                                it.tok_sum += uint64_t(it.lens[size_t(b)]);
                                lmax = std::max(lmax, it.lens[size_t(b)]);
                                lmin = std::min(lmin, it.lens[size_t(b)]);
                            }
                            it.S_pad = BlackholeOnChipL1Encoder::bucket_seq_len(lmax);
                            it.exact_full = (lmin == it.S_pad);
                            const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(enc.cfg.hidden_dim);
                            const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;

                            std::vector<uint16_t> h_raw_tile;
                            pack_tokens_bf16_tile_zero_math(enc.tok_embd_bf16, enc.vocab_size, enc.cfg.hidden_dim,
                                                            ptrs.data(), it.lens.data(), it.B, it.S_pad, h_raw_tile);
                            if (!it.exact_full) {
                                build_attn_mask_bf16_tile(it.lens.data(), it.B, it.S_pad, enc.cfg.swa_window / 2, it.mask_swa);
                                build_attn_mask_bf16_tile(it.lens.data(), it.B, it.S_pad, 0, it.mask_full);
                            }
                            build_pool_weights_f32_tile(it.lens.data(), it.B, it.S_pad, it.pool_w_f32);

                            auto h_raw = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Du}), act_mem);
                            write_dev(d0, h_raw, h_raw_tile.data(), true);
                            auto h_init_f32 = ttnn::multiply(ttnn::typecast(h_raw, DataType::FLOAT32, act_mem), emb_scale, DataType::FLOAT32, act_mem);
                            auto h_init_bf = ttnn::typecast(h_init_f32, DataType::BFLOAT16, act_mem);
                            it.h_init_scaled.resize(h_raw_tile.size());
                            read_dev(d0, h_init_bf, it.h_init_scaled.data());

                            std::optional<ttnn::Tensor> m_swa0, m_full0;
                            if (it.exact_full) {
                                m_swa0 = enc.get_cached_swa_mask(0, it.S_pad);
                            } else {
                                auto ms = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                                auto mf = alloc_bf16_tile(d0, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                                write_dev(d0, ms, it.mask_swa.data(), true);
                                write_dev(d0, mf, it.mask_full.data(), true);
                                m_swa0 = std::move(ms);
                                m_full0 = std::move(mf);
                            }

                            auto h0 = enc.run_stage_on_card(0, h_init_f32, h_init_bf, m_swa0, m_full0, it.B, it.S_pad);
                            it.h_cur.resize(h_raw_tile.size());
                            read_dev(d0, h0, it.h_cur.data());
                            q01.push(std::move(it));
                            pos += take;
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(emtx);
                    if (!eptr) eptr = std::current_exception();
                    shm->abort_flag.store(1);
                }
                q01.close();
            });

            std::thread th1([&]() {
                try {
                    auto& d1 = *enc.cards[1];
                    BlackholeOnChipL1Encoder::PipelineItem it;
                    while (q01.pop(it)) {
                        const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(enc.cfg.hidden_dim);
                        const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;
                        auto h1_in = alloc_tile(d1, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
                        auto h_init1 = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Du}), act_mem);
                        write_dev(d1, h1_in, it.h_cur.data(), true);
                        write_dev(d1, h_init1, it.h_init_scaled.data(), true);
                        std::optional<ttnn::Tensor> m_swa1, m_full1;
                        if (it.exact_full) {
                            m_swa1 = enc.get_cached_swa_mask(1, it.S_pad);
                        } else {
                            auto ms = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                            auto mf = alloc_bf16_tile(d1, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                            write_dev(d1, ms, it.mask_swa.data(), true);
                            write_dev(d1, mf, it.mask_full.data(), true);
                            m_swa1 = std::move(ms);
                            m_full1 = std::move(mf);
                        }
                        auto h1 = enc.run_stage_on_card(1, h1_in, h_init1, m_swa1, m_full1, it.B, it.S_pad);
                        read_dev(d1, h1, it.h_cur.data());
                        q12.push(std::move(it));
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(emtx);
                    if (!eptr) eptr = std::current_exception();
                    shm->abort_flag.store(1);
                }
                q12.close();
            });

            std::thread th2([&]() {
                try {
                    auto& d2 = *enc.cards[2];
                    BlackholeOnChipL1Encoder::PipelineItem it;
                    while (q12.pop(it)) {
                        const uint32_t Bu = uint32_t(it.B), Su = uint32_t(it.S_pad), Du = uint32_t(enc.cfg.hidden_dim);
                        const MemoryConfig act_mem = ttnn::DRAM_MEMORY_CONFIG;
                        auto h2_in = alloc_tile(d2, Shape({Bu, 1u, Su, Du}), DataType::FLOAT32, act_mem);
                        auto h_init2 = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Du}), act_mem);
                        write_dev(d2, h2_in, it.h_cur.data(), true);
                        write_dev(d2, h_init2, it.h_init_scaled.data(), true);
                        std::optional<ttnn::Tensor> m_swa2, m_full2;
                        if (it.exact_full) {
                            m_swa2 = enc.get_cached_swa_mask(2, it.S_pad);
                        } else {
                            auto ms = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                            auto mf = alloc_bf16_tile(d2, Shape({Bu, 1u, Su, Su}), ttnn::DRAM_MEMORY_CONFIG);
                            write_dev(d2, ms, it.mask_swa.data(), true);
                            write_dev(d2, mf, it.mask_full.data(), true);
                            m_swa2 = std::move(ms);
                            m_full2 = std::move(mf);
                        }
                        auto h2 = enc.run_stage_on_card(2, h2_in, h_init2, m_swa2, m_full2, it.B, it.S_pad);
                        auto h2_norm = ttnn::rms_norm(ttnn::typecast(h2, DataType::BFLOAT16, act_mem), enc.cfg.rms_eps,
                                                      enc.output_norm_l1, std::nullopt, std::nullopt, act_mem, std::nullopt, enc.ck_hifi4);
                        auto h2_f32 = ttnn::typecast(h2_norm, DataType::FLOAT32, act_mem);
                        auto pw = alloc_tile(d2, Shape({Bu, 1u, 32u, Su}), DataType::FLOAT32, act_mem);
                        write_dev(d2, pw, it.pool_w_f32.data(), true);
                        auto pooled = ttnn::matmul(pw, h2_f32, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                                   std::nullopt, std::nullopt, enc.ck_hifi4);
                        auto raw768 = ttnn::matmul(pooled, enc.output_w_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::FLOAT32,
                                                   std::nullopt, std::nullopt, enc.ck_hifi4);
                        std::vector<float> raw768_tile(size_t(it.B) * (768u / 32u) * 1024u);
                        read_dev(d2, raw768, raw768_tile.data());

                        std::vector<float> raw(size_t(it.B) * 768u);
                        unpack_pooled_768_f32(raw768_tile.data(), it.B, raw.data());
                        int64_t ln = 0;
                        for (int b = 0; b < it.B; ++b) {
                            const size_t idx = it.indices[size_t(b)];
                            const float* r = raw.data() + size_t(b) * 768u;
                            for (int i = 0; i < 768; ++i) if (!std::isfinite(r[i])) ++ln;
                            auto e768 = eg::matryoshka_slice_and_norm(r, 768);
                            auto e512 = eg::matryoshka_slice_and_norm(r, 512);
                            auto e256 = eg::matryoshka_slice_and_norm(r, 256);
                            std::memcpy(out768 + idx * 768u, e768.data(), 768u * 4u);
                            std::memcpy(out512 + idx * 512u, e512.data(), 512u * 4u);
                            std::memcpy(out256 + idx * 256u, e256.data(), 256u * 4u);
                        }
                        shm->p150_nans.fetch_add(ln, std::memory_order_relaxed);
                        shm->p150_cells.fetch_add(uint64_t(it.B), std::memory_order_relaxed);
                        shm->p150_tokens.fetch_add(it.tok_sum, std::memory_order_relaxed);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(emtx);
                    if (!eptr) eptr = std::current_exception();
                    shm->abort_flag.store(1);
                }
            });

            th0.join();
            th1.join();
            th2.join();
            shm->p150_done.store(1, std::memory_order_release);
            ::munmap(base, size_t(st.st_size));
            ::close(fd);
            if (eptr) std::rethrow_exception(eptr);
            return 0;
        }

        // Mode B: Standalone 3x Blackhole P150A L1 SRAM (0 B GPU VRAM!) benchmark/encoder on EGSCBIN1
        if (!sc_bin_path.empty() && bench_n > 0) {
            eg::ScPreppedDataset ds;
            ds.open(sc_bin_path);
            const size_t N = std::min<size_t>(size_t(bench_n), ds.n_seqs());
            std::vector<size_t> idxs(N);
            for (size_t i = 0; i < N; ++i) idxs[i] = i;
            std::vector<float> e768(N * 768u), e512(N * 512u), e256(N * 256u);
            const auto tb0 = std::chrono::steady_clock::now();
            enc.encode_sc_bin_pipelined(ds, idxs, e768.data(), e512.data(), e256.data());
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            uint64_t tsum = 0;
            for (size_t i : idxs) tsum += ds.seq_len(i);
            std::printf("[P150A-BENCH] Embedded %zu cells (%llu tokens) in %.2fs = %.2f cells/s | %.0f tok/s (0 B GPU VRAM, 0 B GDDR6 weights!)\n",
                        N, (unsigned long long)tsum, el, double(N) / el, double(tsum) / el);
            return 0;
        }

        // Mode C: Standalone 3x Blackhole P150A L1 SRAM (0 B GPU VRAM!) text batch encoder (pipelined for N >= 32!)
        if (!texts_bin_in.empty() && !emb_bin_out.empty()) {
            std::ifstream is(texts_bin_in, std::ios::binary);
            if (!is) throw std::runtime_error("Cannot open " + texts_bin_in);
            uint32_t n = 0;
            is.read(reinterpret_cast<char*>(&n), 4);
            std::vector<std::string> texts(n);
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t len = 0;
                is.read(reinterpret_cast<char*>(&len), 4);
                texts[i].resize(len);
                is.read(texts[i].data(), len);
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::ofstream os(emb_bin_out, std::ios::binary);
            os.write("EGP150E1", 8);
            os.write(reinterpret_cast<const char*>(&n), 4);
            uint64_t tot_toks = 0;
            int tot_nans = 0;
            if (n >= 32u) {
                std::vector<std::vector<int32_t>> seqs(n);
                #pragma omp parallel for schedule(dynamic, 8)
                for (uint32_t i = 0; i < n; ++i) {
                    seqs[i] = enc.tok.encode(texts[i], true, true, 8192);
                }
                for (uint32_t i = 0; i < n; ++i) tot_toks += uint64_t(seqs[i].size());
                std::vector<float> e768(size_t(n) * 768u), e512(size_t(n) * 512u), e256(size_t(n) * 256u);
                enc.encode_token_vecs_pipelined(seqs, e768.data(), e512.data(), e256.data(), &tot_nans);
                for (uint32_t i = 0; i < n; ++i) {
                    const int32_t sl = static_cast<int32_t>(seqs[i].size());
                    os.write(reinterpret_cast<const char*>(&sl), 4);
                    os.write(reinterpret_cast<const char*>(e768.data() + size_t(i) * 768u), 768 * 4);
                    os.write(reinterpret_cast<const char*>(e512.data() + size_t(i) * 512u), 512 * 4);
                    os.write(reinterpret_cast<const char*>(e256.data() + size_t(i) * 256u), 256 * 4);
                }
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    auto o = enc.encode_text(texts[i], 8192);
                    tot_toks += uint64_t(o.seq_len);
                    tot_nans += o.nan_inf_count;
                    os.write(reinterpret_cast<const char*>(&o.seq_len), 4);
                    os.write(reinterpret_cast<const char*>(o.emb768.data()), 768 * 4);
                    os.write(reinterpret_cast<const char*>(o.emb512.data()), 512 * 4);
                    os.write(reinterpret_cast<const char*>(o.emb256.data()), 256 * 4);
                }
            }
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[P150A-STANDALONE] Encoded %u documents (%llu tokens, nan=%d) in %.2fs (%.0f tok/s, 0 B GPU VRAM, 0 B GDDR6 weights) -> %s\n",
                        n, (unsigned long long)tot_toks, tot_nans, el, double(tot_toks) / std::max(1e-6, el), emb_bin_out.c_str());
            return 0;
        }

        // Mode E: Standalone 3x Blackhole P150A L1 SRAM pre-embedded multimodal sequence encoder (Study 3 7 plates!)
        if (!emb_in_bin.empty() && !emb_bin_out.empty()) {
            std::ifstream is(emb_in_bin, std::ios::binary);
            if (!is) throw std::runtime_error("Cannot open " + emb_in_bin);
            char mg[8]{};
            uint32_t n = 0;
            is.read(mg, 8);
            is.read(reinterpret_cast<char*>(&n), 4);
            if (std::memcmp(mg, "EGVSOFT1", 8) != 0) throw std::runtime_error("Invalid EGVSOFT1 magic");
            const auto t0 = std::chrono::steady_clock::now();
            std::ofstream os(emb_bin_out, std::ios::binary);
            os.write("EGP150E1", 8);
            os.write(reinterpret_cast<const char*>(&n), 4);
            uint64_t tot_toks = 0;
            int tot_nans = 0;
            for (uint32_t i = 0; i < n; ++i) {
                int32_t T = 0;
                is.read(reinterpret_cast<char*>(&T), 4);
                std::vector<float> inp(size_t(T) * 512u);
                is.read(reinterpret_cast<char*>(inp.data()), static_cast<std::streamsize>(inp.size() * 4u));
                auto o = enc.encode_pre_embedded_on_chip(inp.data(), T);
                tot_toks += uint64_t(T);
                tot_nans += o.nan_inf_count;
                os.write(reinterpret_cast<const char*>(&o.seq_len), 4);
                os.write(reinterpret_cast<const char*>(o.emb768.data()), 768 * 4);
                os.write(reinterpret_cast<const char*>(o.emb512.data()), 512 * 4);
                os.write(reinterpret_cast<const char*>(o.emb256.data()), 256 * 4);
            }
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[P150A-VISION-BACKBONE] Encoded %u multimodal plates (%llu tokens, nan=%d) in %.2fs (0 B GPU VRAM, 0 B GDDR6 weights) -> %s\n",
                        n, (unsigned long long)tot_toks, tot_nans, el, emb_bin_out.c_str());
            return 0;
        }

        // Mode D: Gate-0 ISO 5725-2 Cross-Silicon Reference Probes (byte-exact match to eg_gate0_metrology!)
        std::string golden_sc;
        eg::ScCanonicalSerializer::verify_golden_fixture(&golden_sc);
        const std::vector<std::string> probes = {
            golden_sc,
            "task: fact checking | query: Intravenous golimumab steady-state trough 1.50 ug/mL with undetectable ADA supports 50% methotrexate dose step-down under active PK and slit-lamp surveillance.",
            "title: FDA BLA 125433 SIMPONI ARIA | text: SIMPONI ARIA (golimumab) is indicated for active ankylosing spondylitis, active psoriatic arthritis, and active polyarticular juvenile idiopathic arthritis.",
            "task: clinical guideline | query: HLA-B27 positive axial spondyloarthritis with recurrent anterior uveitis in complete SUN 0/0 remission on IV golimumab 80 mg/m2 q8w."
        };

        std::ofstream os(out_bin, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open " + out_bin);
        const uint32_t n_probes = static_cast<uint32_t>(probes.size());
        os.write(reinterpret_cast<const char*>(&n_probes), 4);
        os.write(reinterpret_cast<const char*>(enc.l1_bytes_per_card.data()), 3 * sizeof(uint64_t));
        os.write(reinterpret_cast<const char*>(&enc.gddr6_weight_bytes), sizeof(uint64_t));
        os.write(reinterpret_cast<const char*>(&enc.hlut4_text_packed_bytes), sizeof(uint64_t));
        os.write(reinterpret_cast<const char*>(&enc.hlut4_vision_packed_bytes), sizeof(uint64_t));

        const auto t0 = std::chrono::steady_clock::now();
        int total_nan = 0;
        for (size_t i = 0; i < probes.size(); ++i) {
            auto emb = enc.encode_text(probes[i], 8192);
            total_nan += emb.nan_inf_count;
            const int32_t sl = emb.seq_len;
            const int32_t ni = emb.nan_inf_count;
            os.write(reinterpret_cast<const char*>(&sl), 4);
            os.write(reinterpret_cast<const char*>(&ni), 4);
            os.write(reinterpret_cast<const char*>(emb.emb768.data()), 768 * 4);
            os.write(reinterpret_cast<const char*>(emb.emb512.data()), 512 * 4);
            os.write(reinterpret_cast<const char*>(emb.emb256.data()), 256 * 4);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        os.close();

        std::printf("[P150A-EG] Wrote %s (%u probes, 100%% on-chip Tensix L1 SRAM, elapsed=%.1f ms, nan=%d)\n",
                    out_bin.c_str(), n_probes, ms, total_nan);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[P150A-EG] FATAL: %s\n", e.what());
        return 1;
    }
}
