// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 EPYC 7542 FP32 Reference Encoder for google/embeddinggemma-biomed
// (24L Gemma-Embedding2 Text/Single-Cell Backbone + 16L Gemma4V Vision Encoder, ZERO FP16 activations)
#pragma once

#include "eg_gguf.hpp"
#include "eg_hlut4.hpp"
#include "eg_image.hpp"
#include "eg_stats.hpp"
#include "eg_tokenizer.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace eg {

struct EmbeddingOutput {
    std::vector<float> emb768; // L2-normalized 768d (FP64 Kahan norm)
    std::vector<float> emb512; // Sliced & L2 re-normalized 512d
    std::vector<float> emb256; // Sliced & L2 re-normalized 256d
    int seq_len = 0;
    int vision_soft_tokens = 0;
    int nan_inf_count = 0;
};

struct EgModelConfig {
    int n_layers = 24;
    int hidden_dim = 512;
    int ffn_dim = 2048;
    int out_dim = 768;
    int ple_dim = 512;
    int n_q_heads = 4;
    int swa_window = 1024;
    int head_dim_swa = 256;
    int head_dim_full = 512;
    float rope_base_swa = 10000.0f;
    float rope_base_full = 1000000.0f;
    float rms_eps = 1e-6f;
    std::array<bool, 24> is_swa{};
    std::array<int, 24> n_kv_heads{};

    // Vision (Gemma4V)
    int v_layers = 16;
    int v_dim = 768;
    int v_ffn_dim = 3072;
    int v_heads = 12;
    int v_head_dim = 64;
    int v_patch_size = 16;
    int v_merge_size = 3;
    int v_pos_size = 10240;
    float v_rope_theta = 100.0f;
    float v_eps = 1e-6f;
};

class CpuFp32Encoder {
public:
    void load(const std::string& text_gguf_path, const std::string& mmproj_gguf_path = "");

    // Build WHT128-HLUT4 quantized compute weights (for reference parity check against P150A HLUT4)
    void enable_hlut4_emulation(bool enable);

    const EgModelConfig& config() const noexcept { return cfg_; }
    const EgTokenizer& tokenizer() const noexcept { return tok_; }
    bool has_vision() const noexcept { return has_vision_; }

    // Text-only forward pass (returns 768d/512d/256d Matryoshka L2-normalized vectors)
    EmbeddingOutput encode_text(const std::string& text, int max_seq_len = 8192) const;

    // Pre-tokenized text forward pass
    EmbeddingOutput encode_tokens(const std::vector<int32_t>& tokens) const;

    // Vision encoder: returns projected soft tokens [soft_tokens * 512] in FP32
    std::vector<float> encode_vision_tokens(const PreparedVisionInput& img) const;

    // Multimodal / standalone image embedding (replaces <|image|> placeholders or wraps standalone image)
    EmbeddingOutput encode_multimodal(const std::string& text,
                                      const std::vector<PreparedVisionInput>& images,
                                      int max_seq_len = 8192) const;

    // Raw text backbone forward pass over pre-assembled embeddings [T * 512] (already scaled for text tokens)
    EmbeddingOutput forward_text_backbone(const std::vector<float>& inp_embd, int T, int vis_toks = 0) const;

private:
    struct TextLayerW {
        std::vector<float> attn_norm, post_attn_norm, ffn_norm, post_ffn_norm;
        std::vector<float> q_norm, k_norm, ple_post_norm;
        std::vector<float> wq, wk, wv, wo;
        std::vector<float> ffn_gate, ffn_up, ffn_down;
        std::vector<float> ple_gate, ple_proj;
        float layer_scale = 1.0f;
    };

    struct VisionLayerW {
        std::vector<float> ln1, ln2, attn_post_norm, ffn_post_norm;
        std::vector<float> q_norm, k_norm;
        std::vector<float> wq, wk, wv, wo;
        std::vector<float> ffn_gate, ffn_up, ffn_down;
    };

    EgModelConfig cfg_;
    GgufFile text_gguf_;
    GgufFile mm_gguf_;
    EgTokenizer tok_;
    bool has_vision_ = false;
    bool use_hlut4_ = false;

    const uint16_t* tok_embd_bf16_ = nullptr; // [262144, 512] mmap'd zero-copy
    std::vector<float> ple_model_proj_;       // [24*512, 512]
    std::vector<float> ple_proj_norm_;        // [512]
    std::vector<float> output_norm_;          // [512]
    std::vector<float> output_w_;             // [768, 512]
    std::vector<TextLayerW> layers_;

    // Vision weights (only v.* and mm.input_projection; audio a.* strictly stripped!)
    std::vector<float> v_patch_embd_;         // [768, 3, 16, 16]
    std::vector<float> v_pos_embd_;           // [2, 10240, 768]
    std::vector<float> mm_input_proj_;        // [512, 768]
    std::vector<VisionLayerW> v_layers_;

    // Optional HLUT4 dequantized weight copies for exact software parity checking
    std::vector<TextLayerW> layers_hlut4_;
    std::vector<VisionLayerW> v_layers_hlut4_;
};

} // namespace eg
