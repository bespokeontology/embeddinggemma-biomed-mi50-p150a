// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / gfx906 HIP 100% On-Device Zero-Scratch FP32 Encoder for google/embeddinggemma-biomed
// Strict FP32 activation registers (HARD BAN on FP16 activations, ZERO CPU neural fallback,
// on-device token embedding gather, on-device vision Conv2D, batched strided-batched GEMM attention,
// on-device FP64 Kahan mean-pooling + Matryoshka post-slice L2 normalization).
#pragma once

#include "eg_cpu_fp32_encoder.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace eg {

struct TokenSpan {
    const int32_t* ptr = nullptr;
    int32_t len = 0;
};

class HipGfx906Encoder {
public:
    HipGfx906Encoder();
    ~HipGfx906Encoder();
    HipGfx906Encoder(const HipGfx906Encoder&) = delete;
    HipGfx906Encoder& operator=(const HipGfx906Encoder&) = delete;

    void load(int device_id,
              const std::string& text_gguf_path,
              const std::string& mmproj_gguf_path = "",
              int max_batch_tokens = 32768);

    void load_shared(int device_id,
                     const GgufFile& text_gguf,
                     const GgufFile* mm_gguf,
                     const EgTokenizer* tok,
                     int max_batch_tokens = 32768);

    EmbeddingOutput encode_text(const std::string& text, int max_seq_len = 8192);

    std::vector<EmbeddingOutput> encode_tokens_batch(const std::vector<std::vector<int32_t>>& batch_tokens);

    // Zero-copy on-device batched forward directly from pre-tokenized spans (B = 1..64).
    // Writes contiguous unit-normalized Matryoshka embeddings [B * 768], [B * 512], [B * 256] directly!
    int encode_spans_batch(const TokenSpan* spans,
                           int B,
                           float* out_768,
                           float* out_512,
                           float* out_256);

    std::vector<float> encode_vision_tokens(const PreparedVisionInput& img);

    // Reload vision 16L + mm.input_projection weights in-place at WHT128-HLUT4 (4), HLUT6 (6), Q8 (8), or FP32 (32)
    void set_vision_quant_bits(const GgufFile& mm_gguf, int qbits);

    EmbeddingOutput encode_multimodal(const std::string& text,
                                      const std::vector<PreparedVisionInput>& images,
                                      int max_seq_len = 8192);

    int device_id() const noexcept;
    const EgTokenizer& tokenizer() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Multi-GPU 5x MI50 data-parallel batch encoder (zero CPU neural math!)
class MultiMi50Pool {
public:
    void init(const std::vector<int>& device_ids,
              const std::string& text_gguf_path,
              const std::string& mmproj_gguf_path = "",
              int max_batch_tokens = 32768);

    const EgTokenizer& tokenizer() const noexcept { return tok_; }
    size_t num_devices() const noexcept { return workers_.size(); }
    HipGfx906Encoder& worker(size_t i) { return *workers_.at(i); }

    void encode_texts_parallel(const std::vector<std::string>& texts,
                               int max_seq_len,
                               std::vector<float>& out_768,
                               std::vector<float>& out_512,
                               std::vector<float>& out_256,
                               int* total_nan_inf = nullptr);

    EmbeddingOutput encode_text(const std::string& text, int max_seq_len = 8192);
    EmbeddingOutput encode_multimodal(const std::string& text,
                                      const std::vector<PreparedVisionInput>& images,
                                      int max_seq_len = 8192);

private:
    GgufFile text_gguf_;
    GgufFile mm_gguf_;
    bool has_mm_ = false;
    EgTokenizer tok_;
    std::vector<std::unique_ptr<HipGfx906Encoder>> workers_;
};

} // namespace eg
