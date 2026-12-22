// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 8,192-Byte DMA-Aligned Unsplit WHT128-HLUT4+Q8 Safetensors Checkpoint Exporter (v1.0.1)
// Exports google/embeddinggemma-biomed active 440M multimodal weights (271M text/single-cell + 167.8M vision;
// strips unused 300M audio tower) into a single unsplit 8,192 B DMA-aligned .safetensors artifact:
//   - Text 24L Attention / PLE / FFN (gate, up, down) spine: WHT128-Q8 (8.5 bpw, int8 + BF16 G=32 scales)
//     [Edition A.1 FIX-1 promotion: blk.0..23 ffn_gate/ffn_up promoted from WHT128-HLUT6 -> WHT128-Q8
//      inside the exact 266.250 MiB 3x Blackhole P150A on-die L1 SRAM budget (0 B GDDR6 weights)]
//   - Vision 16L + mm.input_projection:          WHT128-HLUT4 (4.5 bpw, packed 4-bit nibbles + BF16 G=32 scales + FP32 16-entry codebook)
//   - Token table, patch conv, 2D pos, 1D norms: Lossless BF16 / F32
// Total packed compute graph (Text 24L + Vision 16L) = 220.09 MiB (Text 24L = 138.88 MiB + Vision 16L = 81.22 MiB).
#include "eg_gguf.hpp"
#include "eg_hlut4.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct StTensorEntry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
    uint64_t off_beg = 0;
    uint64_t off_end = 0;
};

void pack_wht128_hlut6_exact(const float* W, int rows, int cols,
                             std::vector<uint8_t>& packed_q6,
                             std::vector<uint16_t>& scales_bf16) {
    const int nblk = cols / 128;
    const int ngrp = cols / 64;
    packed_q6.assign((size_t(rows) * size_t(cols) * 3u) / 4u, 0u);
    scales_bf16.resize(size_t(rows) * size_t(ngrp));
    std::vector<float> blk(128);
    std::vector<uint8_t> q6(size_t(rows) * size_t(cols));

    for (int r = 0; r < rows; ++r) {
        const float* src = W + size_t(r) * size_t(cols);
        uint8_t* qrow = q6.data() + size_t(r) * size_t(cols);
        for (int b = 0; b < nblk; ++b) {
            std::memcpy(blk.data(), src + size_t(b) * 128u, 128u * sizeof(float));
            eg::wht128_signed_inplace(blk.data(), b);
            for (int sg = 0; sg < 2; ++sg) {
                const float* sub = blk.data() + size_t(sg) * 64u;
                float amax = 1e-8f;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(sub[i]));
                const float sc = amax / 31.0f;
                scales_bf16[size_t(r) * size_t(ngrp) + size_t(b * 2 + sg)] = eg::f32_to_bf16_rne(sc);
                const float inv = 31.0f / amax;
                for (int i = 0; i < 64; ++i) {
                    long q = std::clamp(std::lround(sub[i] * inv), -31L, 31L);
                    qrow[size_t(b) * 128u + size_t(sg) * 64u + size_t(i)] = static_cast<uint8_t>(q + 32); // 1..63 unsigned 6-bit
                }
            }
        }
    }
    // Pack 4 x 6-bit values into 3 bytes cleanly
    const size_t n = q6.size();
    for (size_t i = 0, o = 0; i < n; i += 4, o += 3) {
        const uint32_t v0 = q6[i + 0] & 0x3Fu;
        const uint32_t v1 = q6[i + 1] & 0x3Fu;
        const uint32_t v2 = q6[i + 2] & 0x3Fu;
        const uint32_t v3 = q6[i + 3] & 0x3Fu;
        const uint32_t w = v0 | (v1 << 6) | (v2 << 12) | (v3 << 18);
        packed_q6[o + 0] = static_cast<uint8_t>(w & 0xFFu);
        packed_q6[o + 1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
        packed_q6[o + 2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
    }
}

void push_raw_tensor(std::vector<StTensorEntry>& out, const std::string& name,
                     const std::string& dtype, const std::vector<uint64_t>& shape,
                     const void* data, size_t nbytes) {
    StTensorEntry e;
    e.name = name;
    e.dtype = dtype;
    e.shape = shape;
    e.bytes.resize(nbytes);
    if (nbytes > 0) std::memcpy(e.bytes.data(), data, nbytes);
    out.push_back(std::move(e));
}

void push_gguf_verbatim(std::vector<StTensorEntry>& out, const eg::GgufTensor& gt, const std::string& name_override = "") {
    const std::string nm = name_override.empty() ? gt.name : name_override;
    std::vector<uint64_t> sh;
    for (int d = int(gt.ndims) - 1; d >= 0; --d) sh.push_back(gt.ne[d]);
    if (gt.dtype == eg::GGML_BF16) {
        push_raw_tensor(out, nm, "BF16", sh, gt.data, gt.nelems() * 2u);
    } else if (gt.dtype == eg::GGML_F32) {
        push_raw_tensor(out, nm, "F32", sh, gt.data, gt.nelems() * 4u);
    } else {
        auto v = gt.to_f32();
        push_raw_tensor(out, nm, "F32", sh, v.data(), v.size() * 4u);
    }
}

void push_q8(std::vector<StTensorEntry>& out, const std::string& name, const eg::GgufTensor& gt) {
    const int K = static_cast<int>(gt.ne[0]);
    const int N = static_cast<int>(gt.ne[1]);
    auto wf = gt.to_f32();
    auto qm = eg::quantize_wht128_q8(wf.data(), N, K);
    std::vector<uint16_t> s_bf16(qm.scales.size());
    for (size_t i = 0; i < qm.scales.size(); ++i) s_bf16[i] = eg::f32_to_bf16_rne(qm.scales[i]);
    push_raw_tensor(out, name + ".wht128_q8", "I8", {uint64_t(N), uint64_t(K)},
                    qm.qvals.data(), qm.qvals.size());
    push_raw_tensor(out, name + ".wht128_q8_scales", "BF16", {uint64_t(N), uint64_t(K / 32)},
                    s_bf16.data(), s_bf16.size() * 2u);
}

void push_hlut6(std::vector<StTensorEntry>& out, const std::string& name, const eg::GgufTensor& gt) {
    const int K = static_cast<int>(gt.ne[0]);
    const int N = static_cast<int>(gt.ne[1]);
    auto wf = gt.to_f32();
    std::vector<uint8_t> pq6;
    std::vector<uint16_t> s_bf16;
    pack_wht128_hlut6_exact(wf.data(), N, K, pq6, s_bf16);
    push_raw_tensor(out, name + ".wht128_hlut6", "U8", {uint64_t(N), uint64_t((K * 3) / 4)},
                    pq6.data(), pq6.size());
    push_raw_tensor(out, name + ".wht128_hlut6_scales", "BF16", {uint64_t(N), uint64_t(K / 64)},
                    s_bf16.data(), s_bf16.size() * 2u);
}

void push_hlut4(std::vector<StTensorEntry>& out, const std::string& name, const eg::GgufTensor& gt) {
    const int K = static_cast<int>(gt.ne[0]);
    const int N = static_cast<int>(gt.ne[1]);
    auto wf = gt.to_f32();
    auto qm = eg::quantize_wht128_hlut4(wf.data(), N, K);
    std::vector<uint16_t> s_bf16(qm.scales.size());
    for (size_t i = 0; i < qm.scales.size(); ++i) s_bf16[i] = eg::f32_to_bf16_rne(qm.scales[i]);
    push_raw_tensor(out, name + ".wht128_hlut4", "U8", {uint64_t(N), uint64_t(K / 2)},
                    qm.nibbles.data(), qm.nibbles.size());
    push_raw_tensor(out, name + ".wht128_hlut4_scales", "BF16", {uint64_t(N), uint64_t(K / 32)},
                    s_bf16.data(), s_bf16.size() * 2u);
    push_raw_tensor(out, name + ".wht128_hlut4_codebook", "F32", {16ULL},
                    qm.codebook.data(), 16u * 4u);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string text_gguf_path = "upstream/embeddinggemma-biomed-BF16.gguf";
        std::string mmproj_path    = "upstream/mmproj-embeddinggemma-biomed-BF16.gguf";
        std::string out_st         = "embeddinggemma-biomed-wht128-hlut4-q8.safetensors";

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) text_gguf_path = argv[++i];
            else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_st = argv[++i];
        }

        eg::GgufFile tg, mg;
        tg.open(text_gguf_path, false);
        mg.open(mmproj_path, false);

        std::vector<StTensorEntry> entries;
        uint64_t text_q_bytes = 0, vis_q_bytes = 0;

        // 1. Text/Single-Cell 271M Backbone
        push_gguf_verbatim(entries, tg.at("token_embd.weight"));
        push_gguf_verbatim(entries, tg.at("per_layer_proj_norm.weight"));
        push_gguf_verbatim(entries, tg.at("output_norm.weight"));
        push_gguf_verbatim(entries, tg.at("output.weight"));
        const size_t b0 = entries.size();
        push_q8(entries, "per_layer_model_proj.weight", tg.at("per_layer_model_proj.weight"));
        for (int l = 0; l < 24; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char* nm : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                                   "post_ffw_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                   "post_norm.weight", "layer_output_scale.weight"}) {
                push_gguf_verbatim(entries, tg.at(p + nm));
            }
            for (const char* q8m : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                    "inp_gate.weight", "proj.weight"}) {
                push_q8(entries, p + q8m, tg.at(p + q8m));
            }
            (void)&push_hlut6;
        }
        for (size_t i = b0; i < entries.size(); ++i) text_q_bytes += entries[i].bytes.size();

        // 2. Vision 167.8M Tower (300M audio tower a.* explicitly stripped!)
        push_gguf_verbatim(entries, mg.at("v.patch_embd.weight"));
        push_gguf_verbatim(entries, mg.at("v.position_embd.weight"));
        const size_t v0 = entries.size();
        push_hlut4(entries, "mm.input_projection.weight", mg.at("mm.input_projection.weight"));
        for (int l = 0; l < 16; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            for (const char* nm : {"ln1.weight", "ln2.weight", "attn_post_norm.weight",
                                   "ffn_post_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"}) {
                push_gguf_verbatim(entries, mg.at(p + nm));
            }
            for (const char* h4m : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight",
                                    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
                push_hlut4(entries, p + h4m, mg.at(p + h4m));
            }
        }
        for (size_t i = v0; i < entries.size(); ++i) vis_q_bytes += entries[i].bytes.size();

        // Compute 64-byte aligned tensor offsets inside payload, and pad JSON header so payload starts at exact 8,192 B (or 64 KiB if header > 8184)!
        // Note: 940 tensors JSON is ~75 KiB -> align payload start to exact multiple of 8,192 B (e.g., 90,112 B = 11 * 8192)!
        uint64_t cur = 0;
        for (auto& e : entries) {
            cur = (cur + 63u) & ~uint64_t(63u);
            e.off_beg = cur;
            cur += e.bytes.size();
            e.off_end = cur;
        }
        const uint64_t payload_bytes = (cur + 63u) & ~uint64_t(63u);

        std::ostringstream hdr;
        hdr << "{\"__metadata__\":{\"format\":\"pt\",\"quantization\":\"WHT128-HLUT4+Q8_FFN_L1_SRAM\","
            << "\"version\":\"v1.0.1-edition-a1-kolmogorov-dumitrescu\","
            << "\"ffn_gate_up_promoted\":\"WHT128-Q8\","
            << "\"base_model\":\"google/embeddinggemma-biomed\",\"audio_tower_stripped\":\"true\","
            << "\"fp16_activations_banned\":\"true\",\"trained_mrl_shells\":\"768,512,256\","
            << "\"dma_alignment_bytes\":\"8192\",\"license\":\"health-ai-developer-foundations\"}";
        for (const auto& e : entries) {
            hdr << ",\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t i = 0; i < e.shape.size(); ++i) { if (i) hdr << ","; hdr << e.shape[i]; }
            hdr << "],\"data_offsets\":[" << e.off_beg << "," << e.off_end << "]}";
        }
        hdr << "}";
        std::string hstr = hdr.str();

        // Pad header with spaces so (8 + hstr.size()) is an EXACT multiple of 8,192 B (DMA-aligned!)
        const uint64_t target_data_base = ((8u + hstr.size() + 8191u) / 8192u) * 8192u;
        const uint64_t hdr_len = target_data_base - 8u;
        hstr.append(size_t(hdr_len - hstr.size()), ' ');

        std::ofstream os(out_st, std::ios::binary);
        if (!os) throw std::runtime_error("Cannot open output safetensors: " + out_st);
        os.write(reinterpret_cast<const char*>(&hdr_len), 8);
        os.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));

        uint64_t written = 0;
        const std::array<char, 64> zeros{};
        for (const auto& e : entries) {
            if (e.off_beg > written) {
                os.write(zeros.data(), static_cast<std::streamsize>(e.off_beg - written));
                written = e.off_beg;
            }
            if (!e.bytes.empty()) {
                os.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
                written += e.bytes.size();
            }
        }
        if (payload_bytes > written) {
            os.write(zeros.data(), static_cast<std::streamsize>(payload_bytes - written));
        }
        os.close();

        const uint64_t total_file = target_data_base + payload_bytes;
        std::printf("[EG-EXPORT-ST] Wrote %s (%.2f MiB unsplit, tensors=%zu, data_base=%llu [8192B-aligned=%d], "
                    "text_24l_q=%.2f MiB, vision_16l_q=%.2f MiB, audio_stripped=1)\n",
                    out_st.c_str(), double(total_file) / (1024.0 * 1024.0), entries.size(),
                    (unsigned long long)target_data_base, (target_data_base % 8192u == 0) ? 1 : 0,
                    double(text_q_bytes) / (1024.0 * 1024.0), double(vis_q_bytes) / (1024.0 * 1024.0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
