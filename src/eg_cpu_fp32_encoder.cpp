// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 EPYC 7542 FP32 Reference Encoder for google/embeddinggemma-biomed
#include "eg_cpu_fp32_encoder.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace eg {
namespace {

inline float gelu_tanh_f32(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline void rms_norm_row(const float* x, const float* w, float* y, int d, float eps) noexcept {
    double ss = 0.0;
    for (int i = 0; i < d; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / double(d) + double(eps)));
    if (w) {
        for (int i = 0; i < d; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < d; ++i) y[i] = x[i] * inv;
    }
}

// Y[T, N] = X[T, K] * W[N, K]^T (strict FP32 accumulation, OpenMP parallel)
void linear_f32(const float* X, const float* W, float* Y, int T, int K, int N) {
    #pragma omp parallel for schedule(static) if(T * N >= 4096)
    for (int t = 0; t < T; ++t) {
        const float* xt = X + size_t(t) * size_t(K);
        float* yt = Y + size_t(t) * size_t(N);
        for (int n = 0; n < N; ++n) {
            const float* wn = W + size_t(n) * size_t(K);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int k = 0;
            for (; k + 3 < K; k += 4) {
                acc0 += xt[k + 0] * wn[k + 0];
                acc1 += xt[k + 1] * wn[k + 1];
                acc2 += xt[k + 2] * wn[k + 2];
                acc3 += xt[k + 3] * wn[k + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; k < K; ++k) acc += xt[k] * wn[k];
            yt[n] = acc;
        }
    }
}

void apply_neox_rope_1d(float* vec, int head_dim, int pos, float freq_base) noexcept {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double inv_f = 1.0 / std::pow(double(freq_base), double(2 * i) / double(head_dim));
        const double ang = double(pos) * inv_f;
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i]        = x0 * cs - x1 * sn;
        vec[i + half] = x0 * sn + x1 * cs;
    }
}

void apply_neox_rope_2d(float* vec, int head_dim, int pos_x, int pos_y, float theta) noexcept {
    const int half = head_dim / 2; // 32
    const int qtr = half / 2;      // 16
    for (int i = 0; i < qtr; ++i) {
        const double inv_f = 1.0 / std::pow(double(theta), double(2 * i) / double(half));
        // x on [0..31]
        {
            const double ang = double(pos_x) * inv_f;
            const float cs = static_cast<float>(std::cos(ang));
            const float sn = static_cast<float>(std::sin(ang));
            const float x0 = vec[i];
            const float x1 = vec[i + qtr];
            vec[i]       = x0 * cs - x1 * sn;
            vec[i + qtr] = x0 * sn + x1 * cs;
        }
        // y on [32..63]
        {
            const double ang = double(pos_y) * inv_f;
            const float cs = static_cast<float>(std::cos(ang));
            const float sn = static_cast<float>(std::sin(ang));
            const float y0 = vec[half + i];
            const float y1 = vec[half + i + qtr];
            vec[half + i]       = y0 * cs - y1 * sn;
            vec[half + i + qtr] = y0 * sn + y1 * cs;
        }
    }
}

} // namespace

void CpuFp32Encoder::load(const std::string& text_gguf_path, const std::string& mmproj_gguf_path) {
    text_gguf_.open(text_gguf_path, true);
    tok_.load_from_gguf(text_gguf_);

    cfg_.n_layers = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.block_count", 24));
    cfg_.hidden_dim = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.embedding_length", 512));
    cfg_.ffn_dim = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.feed_forward_length", 2048));
    cfg_.out_dim = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.embedding_length_out", 768));
    cfg_.ple_dim = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.embedding_length_per_layer_input", 512));
    cfg_.n_q_heads = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.attention.head_count", 4));
    cfg_.swa_window = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.attention.sliding_window", 1024));
    cfg_.head_dim_swa = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.attention.key_length_swa", 256));
    cfg_.head_dim_full = static_cast<int>(text_gguf_.get_u32("gemma-embedding2.attention.key_length", 512));
    cfg_.rope_base_swa = text_gguf_.get_f32("gemma-embedding2.rope.freq_base_swa", 10000.0f);
    cfg_.rope_base_full = text_gguf_.get_f32("gemma-embedding2.rope.freq_base", 1000000.0f);
    cfg_.rms_eps = text_gguf_.get_f32("gemma-embedding2.attention.layer_norm_rms_epsilon", 1e-6f);

    const auto& swa_pat = text_gguf_.get_bool_arr("gemma-embedding2.attention.sliding_window_pattern");
    const auto& kv_arr = text_gguf_.get_i32_arr("gemma-embedding2.attention.head_count_kv");
    for (int l = 0; l < cfg_.n_layers; ++l) {
        cfg_.is_swa[static_cast<size_t>(l)] = (swa_pat[static_cast<size_t>(l)] != 0);
        cfg_.n_kv_heads[static_cast<size_t>(l)] = kv_arr[static_cast<size_t>(l)];
    }

    tok_embd_bf16_ = text_gguf_.at("token_embd.weight").as_bf16();
    ple_model_proj_ = text_gguf_.at("per_layer_model_proj.weight").to_f32();
    ple_proj_norm_ = text_gguf_.at("per_layer_proj_norm.weight").to_f32();
    output_norm_ = text_gguf_.at("output_norm.weight").to_f32();
    output_w_ = text_gguf_.at("output.weight").to_f32();

    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& L = layers_[static_cast<size_t>(l)];
        L.attn_norm = text_gguf_.at(p + "attn_norm.weight").to_f32();
        L.post_attn_norm = text_gguf_.at(p + "post_attention_norm.weight").to_f32();
        L.ffn_norm = text_gguf_.at(p + "ffn_norm.weight").to_f32();
        L.post_ffn_norm = text_gguf_.at(p + "post_ffw_norm.weight").to_f32();
        L.q_norm = text_gguf_.at(p + "attn_q_norm.weight").to_f32();
        L.k_norm = text_gguf_.at(p + "attn_k_norm.weight").to_f32();
        L.ple_post_norm = text_gguf_.at(p + "post_norm.weight").to_f32();
        L.wq = text_gguf_.at(p + "attn_q.weight").to_f32();
        L.wk = text_gguf_.at(p + "attn_k.weight").to_f32();
        L.wv = text_gguf_.at(p + "attn_v.weight").to_f32();
        L.wo = text_gguf_.at(p + "attn_output.weight").to_f32();
        L.ffn_gate = text_gguf_.at(p + "ffn_gate.weight").to_f32();
        L.ffn_up = text_gguf_.at(p + "ffn_up.weight").to_f32();
        L.ffn_down = text_gguf_.at(p + "ffn_down.weight").to_f32();
        L.ple_gate = text_gguf_.at(p + "inp_gate.weight").to_f32();
        L.ple_proj = text_gguf_.at(p + "proj.weight").to_f32();
        L.layer_scale = text_gguf_.at(p + "layer_output_scale.weight").as_f32()[0];
    }

    has_vision_ = false;
    if (!mmproj_gguf_path.empty()) {
        mm_gguf_.open(mmproj_gguf_path, false);
        // Load ONLY v.* and mm.input_projection.weight — strip the unused 300M audio tower completely!
        cfg_.v_layers = static_cast<int>(mm_gguf_.get_u32("clip.vision.block_count", 16));
        cfg_.v_dim = static_cast<int>(mm_gguf_.get_u32("clip.vision.embedding_length", 768));
        cfg_.v_ffn_dim = static_cast<int>(mm_gguf_.get_u32("clip.vision.feed_forward_length", 3072));
        cfg_.v_heads = static_cast<int>(mm_gguf_.get_u32("clip.vision.attention.head_count", 12));
        cfg_.v_head_dim = cfg_.v_dim / cfg_.v_heads; // 64
        cfg_.v_patch_size = static_cast<int>(mm_gguf_.get_u32("clip.vision.patch_size", 16));
        cfg_.v_merge_size = 3;
        cfg_.v_rope_theta = 100.0f;
        cfg_.v_eps = mm_gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

        v_patch_embd_ = mm_gguf_.at("v.patch_embd.weight").to_f32();
        v_pos_embd_ = mm_gguf_.at("v.position_embd.weight").to_f32();
        cfg_.v_pos_size = static_cast<int>(mm_gguf_.at("v.position_embd.weight").ne[1]);
        mm_input_proj_ = mm_gguf_.at("mm.input_projection.weight").to_f32();

        v_layers_.resize(static_cast<size_t>(cfg_.v_layers));
        for (int l = 0; l < cfg_.v_layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            auto& V = v_layers_[static_cast<size_t>(l)];
            V.ln1 = mm_gguf_.at(p + "ln1.weight").to_f32();
            V.ln2 = mm_gguf_.at(p + "ln2.weight").to_f32();
            V.attn_post_norm = mm_gguf_.at(p + "attn_post_norm.weight").to_f32();
            V.ffn_post_norm = mm_gguf_.at(p + "ffn_post_norm.weight").to_f32();
            V.q_norm = mm_gguf_.at(p + "attn_q_norm.weight").to_f32();
            V.k_norm = mm_gguf_.at(p + "attn_k_norm.weight").to_f32();
            V.wq = mm_gguf_.at(p + "attn_q.weight").to_f32();
            V.wk = mm_gguf_.at(p + "attn_k.weight").to_f32();
            V.wv = mm_gguf_.at(p + "attn_v.weight").to_f32();
            V.wo = mm_gguf_.at(p + "attn_out.weight").to_f32();
            V.ffn_gate = mm_gguf_.at(p + "ffn_gate.weight").to_f32();
            V.ffn_up = mm_gguf_.at(p + "ffn_up.weight").to_f32();
            V.ffn_down = mm_gguf_.at(p + "ffn_down.weight").to_f32();
        }
        has_vision_ = true;
    }
}

void CpuFp32Encoder::enable_hlut4_emulation(bool enable) {
    use_hlut4_ = enable;
    if (enable && layers_hlut4_.empty()) {
        layers_hlut4_ = layers_;
        const int D = cfg_.hidden_dim;
        const int F = cfg_.ffn_dim;
        for (int l = 0; l < cfg_.n_layers; ++l) {
            auto& L = layers_hlut4_[static_cast<size_t>(l)];
            const int hd = cfg_.is_swa[static_cast<size_t>(l)] ? cfg_.head_dim_swa : cfg_.head_dim_full;
            const int qd = cfg_.n_q_heads * hd;
            const int kvd = cfg_.n_kv_heads[static_cast<size_t>(l)] * hd;
            L.wq = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.wq.data(), qd, D));
            L.wk = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.wk.data(), kvd, D));
            L.wv = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.wv.data(), kvd, D));
            L.wo = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.wo.data(), D, qd));
            L.ffn_gate = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.ffn_gate.data(), F, D));
            L.ffn_up   = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.ffn_up.data(), F, D));
            L.ffn_down = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.ffn_down.data(), D, F));
            L.ple_gate = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.ple_gate.data(), cfg_.ple_dim, D));
            L.ple_proj = dequantize_wht128_hlut4(quantize_wht128_hlut4(L.ple_proj.data(), D, cfg_.ple_dim));
        }
        if (has_vision_) {
            v_layers_hlut4_ = v_layers_;
            for (int l = 0; l < cfg_.v_layers; ++l) {
                auto& V = v_layers_hlut4_[static_cast<size_t>(l)];
                V.wq = dequantize_wht128_hlut4(quantize_wht128_hlut4(V.wq.data(), cfg_.v_dim, cfg_.v_dim));
                V.wk = dequantize_wht128_hlut4(quantize_wht128_hlut4(V.wk.data(), cfg_.v_dim, cfg_.v_dim));
                V.wv = dequantize_wht128_hlut4(quantize_wht128_hlut4(V.wv.data(), cfg_.v_dim, cfg_.v_dim));
                V.wo = dequantize_wht128_hlut4(quantize_wht128_hlut4(V.wo.data(), cfg_.v_dim, cfg_.v_dim));
                V.ffn_gate = dequantize_wht128_hlut4(quantize_wht128_hlut4(V.ffn_gate.data(), cfg_.v_ffn_dim, cfg_.v_dim));
                V.ffn_up   = dequantize_wht128_hlut4(quantize_wht128_hlut4(V.ffn_up.data(), cfg_.v_ffn_dim, cfg_.v_dim));
                V.ffn_down = dequantize_wht128_hlut4(quantize_wht128_hlut4(V.ffn_down.data(), cfg_.v_dim, cfg_.v_ffn_dim));
            }
        }
    }
}

std::vector<float> CpuFp32Encoder::encode_vision_tokens(const PreparedVisionInput& img) const {
    if (!has_vision_) throw std::runtime_error("Vision tower not loaded");
    const int px = img.patches_x;
    const int py = img.patches_y;
    const int Np = px * py;
    const int Dv = cfg_.v_dim;
    const int Fv = cfg_.v_ffn_dim;
    const int Hv = cfg_.v_heads;
    const int HD = cfg_.v_head_dim;
    const int P = cfg_.v_patch_size;
    const size_t plane = size_t(img.height) * size_t(img.width);

    // 1. Patch Conv2D (16x16 stride 16) + 2D factorized position embeddings (tbl_x[x] + tbl_y[y])
    std::vector<float> h(size_t(Np) * size_t(Dv), 0.0f);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < Np; ++p) {
        const int gx = p % px;
        const int gy = p / px;
        float* hp = h.data() + size_t(p) * size_t(Dv);
        const float* pos_x = v_pos_embd_.data() + size_t(gx) * size_t(Dv);
        const float* pos_y = v_pos_embd_.data() + size_t(cfg_.v_pos_size + gy) * size_t(Dv);
        for (int d = 0; d < Dv; ++d) {
            const float* wd = v_patch_embd_.data() + size_t(d) * size_t(3 * P * P);
            float sum = pos_x[d] + pos_y[d];
            for (int c = 0; c < 3; ++c) {
                const float* img_c = img.chw_norm.data() + size_t(c) * plane;
                const float* wdc = wd + size_t(c * P * P);
                for (int ky = 0; ky < P; ++ky) {
                    const float* irow = img_c + size_t(gy * P + ky) * size_t(img.width) + size_t(gx * P);
                    const float* wrow = wdc + size_t(ky * P);
                    for (int kx = 0; kx < P; ++kx) sum += irow[kx] * wrow[kx];
                }
            }
            hp[d] = sum;
        }
    }

    const auto& vlayers = (use_hlut4_ && !v_layers_hlut4_.empty()) ? v_layers_hlut4_ : v_layers_;
    std::vector<float> norm_buf(size_t(Np) * size_t(Dv));
    std::vector<float> Q(size_t(Np) * size_t(Dv)), K(size_t(Np) * size_t(Dv)), V(size_t(Np) * size_t(Dv));
    std::vector<float> ctx(size_t(Np) * size_t(Dv)), out_buf(size_t(Np) * size_t(Dv));
    std::vector<float> gate(size_t(Np) * size_t(Fv)), up(size_t(Np) * size_t(Fv));

    for (int l = 0; l < cfg_.v_layers; ++l) {
        const auto& L = vlayers[static_cast<size_t>(l)];
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < Np; ++p) {
            rms_norm_row(h.data() + size_t(p) * size_t(Dv), L.ln1.data(),
                         norm_buf.data() + size_t(p) * size_t(Dv), Dv, cfg_.v_eps);
        }
        linear_f32(norm_buf.data(), L.wq.data(), Q.data(), Np, Dv, Dv);
        linear_f32(norm_buf.data(), L.wk.data(), K.data(), Np, Dv, Dv);
        linear_f32(norm_buf.data(), L.wv.data(), V.data(), Np, Dv, Dv);

        #pragma omp parallel for schedule(static)
        for (int p = 0; p < Np; ++p) {
            const int gx = p % px;
            const int gy = p / px;
            for (int hd = 0; hd < Hv; ++hd) {
                float* qp = Q.data() + size_t(p) * size_t(Dv) + size_t(hd) * size_t(HD);
                float* kp = K.data() + size_t(p) * size_t(Dv) + size_t(hd) * size_t(HD);
                float* vp = V.data() + size_t(p) * size_t(Dv) + size_t(hd) * size_t(HD);
                rms_norm_row(qp, L.q_norm.data(), qp, HD, cfg_.v_eps);
                rms_norm_row(kp, L.k_norm.data(), kp, HD, cfg_.v_eps);
                rms_norm_row(vp, nullptr, vp, HD, cfg_.v_eps);
                apply_neox_rope_2d(qp, HD, gx, gy, cfg_.v_rope_theta);
                apply_neox_rope_2d(kp, HD, gx, gy, cfg_.v_rope_theta);
            }
        }

        // Full bidirectional attention with scale = 1.0f
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < Np; ++i) {
            std::vector<float> scores(static_cast<size_t>(Np));
            for (int hd = 0; hd < Hv; ++hd) {
                const float* qi = Q.data() + size_t(i) * size_t(Dv) + size_t(hd) * size_t(HD);
                float smax = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < Np; ++j) {
                    const float* kj = K.data() + size_t(j) * size_t(Dv) + size_t(hd) * size_t(HD);
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                    scores[static_cast<size_t>(j)] = dot;
                    if (dot > smax) smax = dot;
                }
                double ssum = 0.0;
                for (int j = 0; j < Np; ++j) {
                    float w = std::exp(scores[static_cast<size_t>(j)] - smax);
                    scores[static_cast<size_t>(j)] = w;
                    ssum += double(w);
                }
                const float invs = static_cast<float>(1.0 / ssum);
                float* ci = ctx.data() + size_t(i) * size_t(Dv) + size_t(hd) * size_t(HD);
                std::fill(ci, ci + HD, 0.0f);
                for (int j = 0; j < Np; ++j) {
                    const float w = scores[static_cast<size_t>(j)] * invs;
                    const float* vj = V.data() + size_t(j) * size_t(Dv) + size_t(hd) * size_t(HD);
                    for (int d = 0; d < HD; ++d) ci[d] += w * vj[d];
                }
            }
        }

        linear_f32(ctx.data(), L.wo.data(), out_buf.data(), Np, Dv, Dv);
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < Np; ++p) {
            float* op = out_buf.data() + size_t(p) * size_t(Dv);
            float* hp = h.data() + size_t(p) * size_t(Dv);
            rms_norm_row(op, L.attn_post_norm.data(), op, Dv, cfg_.v_eps);
            for (int d = 0; d < Dv; ++d) hp[d] += op[d];
            rms_norm_row(hp, L.ln2.data(), norm_buf.data() + size_t(p) * size_t(Dv), Dv, cfg_.v_eps);
        }

        linear_f32(norm_buf.data(), L.ffn_gate.data(), gate.data(), Np, Dv, Fv);
        linear_f32(norm_buf.data(), L.ffn_up.data(), up.data(), Np, Dv, Fv);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = gelu_tanh_f32(gate[i]) * up[i];
        linear_f32(gate.data(), L.ffn_down.data(), out_buf.data(), Np, Fv, Dv);
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < Np; ++p) {
            float* op = out_buf.data() + size_t(p) * size_t(Dv);
            float* hp = h.data() + size_t(p) * size_t(Dv);
            rms_norm_row(op, L.ffn_post_norm.data(), op, Dv, cfg_.v_eps);
            for (int d = 0; d < Dv; ++d) hp[d] += op[d];
        }
    }

    // Gemma4VisionPooler: 3x3 spatial average pooling -> scale by sqrt(768) -> RMSNorm -> mm.input_projection [768->512]
    const int M = cfg_.v_merge_size; // 3
    const int ox = px / M;
    const int oy = py / M;
    const int Ns = ox * oy;
    const float pool_scale = std::sqrt(float(Dv)) / float(M * M);
    std::vector<float> pooled(size_t(Ns) * size_t(Dv), 0.0f);
    for (int y = 0; y < oy; ++y) {
        for (int x = 0; x < ox; ++x) {
            float* dst = pooled.data() + size_t(y * ox + x) * size_t(Dv);
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const float* src = h.data() + size_t((y * M + dy) * px + (x * M + dx)) * size_t(Dv);
                    for (int d = 0; d < Dv; ++d) dst[d] += src[d];
                }
            }
            for (int d = 0; d < Dv; ++d) dst[d] *= pool_scale;
            // embedding_pre_projection_norm (parameter-free RMSNorm)
            rms_norm_row(dst, nullptr, dst, Dv, cfg_.v_eps);
        }
    }

    std::vector<float> soft_embd(size_t(Ns) * size_t(cfg_.hidden_dim));
    linear_f32(pooled.data(), mm_input_proj_.data(), soft_embd.data(), Ns, Dv, cfg_.hidden_dim);
    return soft_embd;
}

EmbeddingOutput CpuFp32Encoder::forward_text_backbone(const std::vector<float>& inp_embd,
                                                      int T,
                                                      int vis_toks) const {
    const int D = cfg_.hidden_dim;
    const int F = cfg_.ffn_dim;
    const int NL = cfg_.n_layers;
    const int nq = cfg_.n_q_heads;

    std::vector<float> h = inp_embd;

    // 1. Per-layer inputs (PLE): ple = RMSNorm((h @ ple_model_proj) / sqrt(D), ple_proj_norm)
    std::vector<float> ple(size_t(T) * size_t(NL * cfg_.ple_dim));
    linear_f32(h.data(), ple_model_proj_.data(), ple.data(), T, D, NL * cfg_.ple_dim);
    const float inv_sqrt_d = 1.0f / std::sqrt(float(D));
    #pragma omp parallel for schedule(static)
    for (int tl = 0; tl < T * NL; ++tl) {
        float* row = ple.data() + size_t(tl) * size_t(cfg_.ple_dim);
        for (int i = 0; i < cfg_.ple_dim; ++i) row[i] *= inv_sqrt_d;
        rms_norm_row(row, ple_proj_norm_.data(), row, cfg_.ple_dim, cfg_.rms_eps);
    }

    const auto& tlayers = (use_hlut4_ && !layers_hlut4_.empty()) ? layers_hlut4_ : layers_;
    std::vector<float> norm_buf(size_t(T) * size_t(D));
    std::vector<float> Q(size_t(T) * size_t(nq * cfg_.head_dim_full));
    std::vector<float> K(size_t(T) * size_t(2 * cfg_.head_dim_swa));
    std::vector<float> V(size_t(T) * size_t(2 * cfg_.head_dim_swa));
    std::vector<float> ctx(size_t(T) * size_t(nq * cfg_.head_dim_full));
    std::vector<float> out_buf(size_t(T) * size_t(D));
    std::vector<float> gate(size_t(T) * size_t(F)), up(size_t(T) * size_t(F));
    std::vector<float> ple_g(size_t(T) * size_t(cfg_.ple_dim));

    for (int l = 0; l < NL; ++l) {
        const auto& L = tlayers[static_cast<size_t>(l)];
        const bool swa = cfg_.is_swa[static_cast<size_t>(l)];
        const int hd = swa ? cfg_.head_dim_swa : cfg_.head_dim_full;
        const int nkv = cfg_.n_kv_heads[static_cast<size_t>(l)];
        const int qd = nq * hd;
        const int kvd = nkv * hd;
        const float rbase = swa ? cfg_.rope_base_swa : cfg_.rope_base_full;
        const int half_swa = cfg_.swa_window / 2; // 512

        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            rms_norm_row(h.data() + size_t(t) * size_t(D), L.attn_norm.data(),
                         norm_buf.data() + size_t(t) * size_t(D), D, cfg_.rms_eps);
        }

        linear_f32(norm_buf.data(), L.wq.data(), Q.data(), T, D, qd);
        linear_f32(norm_buf.data(), L.wk.data(), K.data(), T, D, kvd);
        linear_f32(norm_buf.data(), L.wv.data(), V.data(), T, D, kvd);

        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            for (int qh = 0; qh < nq; ++qh) {
                float* qp = Q.data() + size_t(t) * size_t(qd) + size_t(qh) * size_t(hd);
                rms_norm_row(qp, L.q_norm.data(), qp, hd, cfg_.rms_eps);
                apply_neox_rope_1d(qp, hd, t, rbase);
            }
            for (int kh = 0; kh < nkv; ++kh) {
                float* kp = K.data() + size_t(t) * size_t(kvd) + size_t(kh) * size_t(hd);
                float* vp = V.data() + size_t(t) * size_t(kvd) + size_t(kh) * size_t(hd);
                rms_norm_row(kp, L.k_norm.data(), kp, hd, cfg_.rms_eps);
                rms_norm_row(vp, nullptr, vp, hd, cfg_.rms_eps);
                apply_neox_rope_1d(kp, hd, t, rbase);
            }
        }

        // Bidirectional attention (scale = 1.0f; symmetric SWA |j-i| <= 512 on local layers, full on global)
        const int group = nq / nkv;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < T; ++i) {
            const int j_beg = swa ? std::max(0, i - half_swa) : 0;
            const int j_end = swa ? std::min(T, i + half_swa + 1) : T;
            const int span = j_end - j_beg;
            std::vector<float> scores(static_cast<size_t>(span));
            for (int qh = 0; qh < nq; ++qh) {
                const int kh = qh / group;
                const float* qi = Q.data() + size_t(i) * size_t(qd) + size_t(qh) * size_t(hd);
                float smax = -std::numeric_limits<float>::infinity();
                for (int j = j_beg; j < j_end; ++j) {
                    const float* kj = K.data() + size_t(j) * size_t(kvd) + size_t(kh) * size_t(hd);
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qi[d] * kj[d];
                    scores[static_cast<size_t>(j - j_beg)] = dot;
                    if (dot > smax) smax = dot;
                }
                double ssum = 0.0;
                for (int s = 0; s < span; ++s) {
                    float w = std::exp(scores[static_cast<size_t>(s)] - smax);
                    scores[static_cast<size_t>(s)] = w;
                    ssum += double(w);
                }
                const float invs = static_cast<float>(1.0 / ssum);
                float* ci = ctx.data() + size_t(i) * size_t(qd) + size_t(qh) * size_t(hd);
                std::fill(ci, ci + hd, 0.0f);
                for (int j = j_beg; j < j_end; ++j) {
                    const float w = scores[static_cast<size_t>(j - j_beg)] * invs;
                    const float* vj = V.data() + size_t(j) * size_t(kvd) + size_t(kh) * size_t(hd);
                    for (int d = 0; d < hd; ++d) ci[d] += w * vj[d];
                }
            }
        }

        linear_f32(ctx.data(), L.wo.data(), out_buf.data(), T, qd, D);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            float* op = out_buf.data() + size_t(t) * size_t(D);
            float* hp = h.data() + size_t(t) * size_t(D);
            rms_norm_row(op, L.post_attn_norm.data(), op, D, cfg_.rms_eps);
            for (int d = 0; d < D; ++d) hp[d] += op[d];
            rms_norm_row(hp, L.ffn_norm.data(), norm_buf.data() + size_t(t) * size_t(D), D, cfg_.rms_eps);
        }

        // GeGLU FFN
        linear_f32(norm_buf.data(), L.ffn_gate.data(), gate.data(), T, D, F);
        linear_f32(norm_buf.data(), L.ffn_up.data(), up.data(), T, D, F);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < size_t(T) * size_t(F); ++i) gate[i] = gelu_tanh_f32(gate[i]) * up[i];
        linear_f32(gate.data(), L.ffn_down.data(), out_buf.data(), T, F, D);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            float* op = out_buf.data() + size_t(t) * size_t(D);
            float* hp = h.data() + size_t(t) * size_t(D);
            rms_norm_row(op, L.post_ffn_norm.data(), op, D, cfg_.rms_eps);
            for (int d = 0; d < D; ++d) hp[d] += op[d];
        }

        // Per-Layer Embedding (PLE) residual
        linear_f32(h.data(), L.ple_gate.data(), ple_g.data(), T, D, cfg_.ple_dim);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            float* pg = ple_g.data() + size_t(t) * size_t(cfg_.ple_dim);
            const float* pl = ple.data() + size_t(t * NL + l) * size_t(cfg_.ple_dim);
            for (int d = 0; d < cfg_.ple_dim; ++d) pg[d] = gelu_tanh_f32(pg[d]) * pl[d];
        }
        linear_f32(ple_g.data(), L.ple_proj.data(), out_buf.data(), T, cfg_.ple_dim, D);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            float* op = out_buf.data() + size_t(t) * size_t(D);
            float* hp = h.data() + size_t(t) * size_t(D);
            rms_norm_row(op, L.ple_post_norm.data(), op, D, cfg_.rms_eps);
            for (int d = 0; d < D; ++d) hp[d] = (hp[d] + op[d]) * L.layer_scale;
        }
    }

    // Final output norm + FP64 Kahan mean pooling over all T tokens -> output.weight [512->768]
    std::vector<double> mean_d(static_cast<size_t>(D), 0.0);
    std::vector<double> comp_d(static_cast<size_t>(D), 0.0);
    int nan_inf = 0;
    for (int t = 0; t < T; ++t) {
        float tmp[512];
        rms_norm_row(h.data() + size_t(t) * size_t(D), output_norm_.data(), tmp, D, cfg_.rms_eps);
        for (int d = 0; d < D; ++d) {
            if (!std::isfinite(tmp[d])) ++nan_inf;
            double y = double(tmp[d]) - comp_d[static_cast<size_t>(d)];
            double s = mean_d[static_cast<size_t>(d)] + y;
            comp_d[static_cast<size_t>(d)] = (s - mean_d[static_cast<size_t>(d)]) - y;
            mean_d[static_cast<size_t>(d)] = s;
        }
    }
    std::vector<float> pooled(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) pooled[static_cast<size_t>(d)] = static_cast<float>(mean_d[static_cast<size_t>(d)] / double(T));

    std::vector<float> raw768(static_cast<size_t>(cfg_.out_dim));
    linear_f32(pooled.data(), output_w_.data(), raw768.data(), 1, D, cfg_.out_dim);
    for (float v : raw768) if (!std::isfinite(v)) ++nan_inf;

    EmbeddingOutput res;
    res.emb768 = matryoshka_slice_and_norm(raw768.data(), 768);
    res.emb512 = matryoshka_slice_and_norm(raw768.data(), 512);
    res.emb256 = matryoshka_slice_and_norm(raw768.data(), 256);
    res.seq_len = T;
    res.vision_soft_tokens = vis_toks;
    res.nan_inf_count = nan_inf;
    return res;
}

EmbeddingOutput CpuFp32Encoder::encode_tokens(const std::vector<int32_t>& tokens) const {
    const int T = static_cast<int>(tokens.size());
    const int D = cfg_.hidden_dim;
    const float emb_scale = std::sqrt(float(D));
    std::vector<float> inp(size_t(T) * size_t(D));
    for (int t = 0; t < T; ++t) {
        const int32_t tid = std::clamp(tokens[static_cast<size_t>(t)], 0, static_cast<int32_t>(tok_.vocab_size()) - 1);
        const uint16_t* row = tok_embd_bf16_ + size_t(tid) * size_t(D);
        float* dst = inp.data() + size_t(t) * size_t(D);
        for (int d = 0; d < D; ++d) dst[d] = bf16_to_f32(row[d]) * emb_scale;
    }
    return forward_text_backbone(inp, T, 0);
}

EmbeddingOutput CpuFp32Encoder::encode_text(const std::string& text, int max_seq_len) const {
    auto toks = tok_.encode(text, true, true, max_seq_len);
    return encode_tokens(toks);
}

EmbeddingOutput CpuFp32Encoder::encode_multimodal(const std::string& text,
                                                  const std::vector<PreparedVisionInput>& images,
                                                  int max_seq_len) const {
    if (images.empty()) return encode_text(text, max_seq_len);
    const int D = cfg_.hidden_dim;
    const float emb_scale = std::sqrt(float(D));

    auto append_tok = [&](std::vector<float>& buf, int32_t tid) {
        const size_t off = buf.size();
        buf.resize(off + size_t(D));
        const uint16_t* row = tok_embd_bf16_ + size_t(tid) * size_t(D);
        for (int d = 0; d < D; ++d) buf[off + size_t(d)] = bf16_to_f32(row[d]) * emb_scale;
    };

    // Build token sequence: if text has <|image|> markers, replace each in order; else prepend/insert images.
    std::string effective = text;
    if (effective.find("<|image|>") == std::string::npos) {
        std::string imgs;
        for (size_t i = 0; i < images.size(); ++i) imgs += "<|image|>";
        effective = imgs + effective;
    }
    auto toks = tok_.encode(effective, true, true, max_seq_len);

    std::vector<float> inp;
    inp.reserve(size_t(max_seq_len) * size_t(D));
    size_t img_idx = 0;
    int total_vis = 0;
    for (int32_t tid : toks) {
        if (tid == EgTokenizer::kImageTokId && img_idx < images.size()) {
            auto vis = encode_vision_tokens(images[img_idx]);
            const int n_soft = images[img_idx].soft_tokens;
            ++img_idx;
            append_tok(inp, EgTokenizer::kImageBegId);
            inp.insert(inp.end(), vis.begin(), vis.end()); // NOT multiplied by sqrt(D)!
            append_tok(inp, EgTokenizer::kImageEndId);
            total_vis += n_soft;
        } else {
            append_tok(inp, tid);
        }
    }
    int T = static_cast<int>(inp.size() / size_t(D));
    if (T > max_seq_len) {
        T = max_seq_len;
        inp.resize(size_t(T) * size_t(D));
    }
    return forward_text_backbone(inp, T, total_vis);
}

} // namespace eg
