// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / gfx906 HIP 100% On-Device Zero-Scratch FP32 Encoder for google/embeddinggemma-biomed
// STRICT FP32 activation registers (ZERO FP16 activations, ZERO CPU neural fallback, ZERO register spill /
// ScratchSize == 0, ZERO non-deterministic FP32 atomicAdd reductions).
// On-device BF16->FP32 token embedding gather, on-device vision Conv2D, batched rocblas_sgemm_strided_batched
// attention with 512-token banded SWA tiling, on-device FP64 Kahan mean pooling + Matryoshka L2 normalization.
#include "hip_gfx906_fp32_encoder.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace eg {
namespace {

inline void hip_chk(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP error [") + msg + "]: " + hipGetErrorString(e));
    }
}

inline void blas_chk(rocblas_status s, const char* msg) {
    if (s != rocblas_status_success) {
        throw std::runtime_error(std::string("rocBLAS error [") + msg + "]: code=" + std::to_string(int(s)));
    }
}

// ============================================================================
// Zero-Scratch gfx906 HIP Kernels (ALL strict FP32 activations, NO FP16!)
// ============================================================================

__device__ __forceinline__ float k_gelu_tanh(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// 100% On-Device BF16->FP32 Token Embedding Gather + sqrt(D) Scaling (Zero CPU gather!)
// Grid = T, Block = 256 (each thread handles 2 dims of D=512). ScratchSize == 0!
__global__ void k_tok_embed_gather_f32(const uint16_t* __restrict__ tok_embd_bf16,
                                       const int32_t* __restrict__ token_ids,
                                       float* __restrict__ out,
                                       int T, int D, int vocab_size, float emb_scale) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t tid = token_ids[t];
    if (tid < 0) tid = 0;
    if (tid >= vocab_size) tid = vocab_size - 1;
    const uint16_t* src = tok_embd_bf16 + size_t(tid) * size_t(D);
    float* dst = out + size_t(t) * size_t(D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const uint32_t bits = static_cast<uint32_t>(src[d]) << 16;
        dst[d] = __uint_as_float(bits) * emb_scale;
    }
}

// 100% On-Device Vision Patch Conv2D (16x16x3 -> Dv=768) + Factorized 2D Position Embedding!
// Grid = (Np, 12), Block = 64 (1 thread per output channel d in 0..767). ScratchSize == 0!
__global__ void k_vis_patch_conv2d_f32(const float* __restrict__ img_chw,
                                       const float* __restrict__ patch_w,
                                       const float* __restrict__ pos_w,
                                       float* __restrict__ out_vh,
                                       int px, int py, int img_w, int img_h,
                                       int Dv, int pos_size) {
    const int p = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    const int Np = px * py;
    if (p >= Np || d >= Dv) return;

    const int gx = p % px;
    const int gy = p / px;
    const size_t plane = size_t(img_w) * size_t(img_h);
    const float* wd = patch_w + size_t(d) * 768u; // 3 * 16 * 16 = 768

    float sum = pos_w[size_t(gx) * size_t(Dv) + size_t(d)]
              + pos_w[size_t(pos_size + gy) * size_t(Dv) + size_t(d)];

    for (int c = 0; c < 3; ++c) {
        const float* img_c = img_chw + size_t(c) * plane;
        const float* wdc = wd + size_t(c) * 256u;
        for (int ky = 0; ky < 16; ++ky) {
            const float* irow = img_c + size_t(gy * 16 + ky) * size_t(img_w) + size_t(gx * 16);
            const float* wrow = wdc + size_t(ky) * 16u;
            #pragma unroll 4
            for (int kx = 0; kx < 16; ++kx) {
                sum = fmaf(irow[kx], wrow[kx], sum);
            }
        }
    }
    out_vh[size_t(p) * size_t(Dv) + size_t(d)] = sum;
}

// Row-wise RMSNorm: Y[row, d] = rms_norm(X[row, d]) * (W ? W[d] : 1.0f)
__global__ void k_rms_norm_f32(const float* __restrict__ X,
                               const float* __restrict__ W,
                               float* __restrict__ Y,
                               int rows, int D, float eps,
                               float pre_scale) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = X + size_t(r) * size_t(D);
    float* yr = Y + size_t(r) * size_t(D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i] * pre_scale;
        ss += v * v;
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned stride = 128u; stride > 0u; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sdata[0] / float(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i] * pre_scale * inv;
        yr[i] = W ? (v * W[i]) : v;
    }
}

// Fused Post-RMSNorm + Residual Add + Layer Scalar
__global__ void k_post_norm_res_scale(float* __restrict__ H,
                                      const float* __restrict__ Delta,
                                      const float* __restrict__ PostW,
                                      int rows, int D, float eps,
                                      float layer_scale) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* dr = Delta + size_t(r) * size_t(D);
    float* hr = H + size_t(r) * size_t(D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = dr[i];
        ss += v * v;
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned stride = 128u; stride > 0u; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sdata[0] / float(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = dr[i] * inv * PostW[i];
        hr[i] = (hr[i] + v) * layer_scale;
    }
}

__global__ void k_geglu_inplace(float* __restrict__ G, const float* __restrict__ U, size_t n) {
    size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (i < n) G[i] = k_gelu_tanh(G[i]) * U[i];
}

__global__ void k_ple_gate_mul(float* __restrict__ G,
                               const float* __restrict__ PLE,
                               int T, int NL, int layer, int D) {
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t total = size_t(T) * size_t(D);
    if (idx >= total) return;
    const int t = static_cast<int>(idx / size_t(D));
    const int d = static_cast<int>(idx % size_t(D));
    const float pl = PLE[(size_t(t) * size_t(NL) + size_t(layer)) * size_t(D) + size_t(d)];
    G[idx] = k_gelu_tanh(G[idx]) * pl;
}

// Fused Head RMSNorm + 1D NEOX RoPE + Layout Transpose [B, L, n_src_h, hd] -> [B * n_dst_h, L, hd]!
// Eliminates separate transpose kernel AND performs GQA/MQA K/V broadcast on the fly!
// Grid = (B * L, n_src_h), Block = 256. ScratchSize == 0!
__global__ void k_head_norm_rope_to_bhsd(const float* __restrict__ X,
                                         const float* __restrict__ W,
                                         const float* __restrict__ rope_cos,
                                         const float* __restrict__ rope_sin,
                                         float* __restrict__ Y_bh,
                                         int B, int L, int n_src_h, int n_dst_h, int head_dim,
                                         float eps, int apply_rope) {
    const int t = blockIdx.x;
    const int sh = blockIdx.y;
    const int T = B * L;
    if (t >= T || sh >= n_src_h) return;

    const int b = t / L;
    const int pos = t - b * L;
    const int group = n_dst_h / n_src_h;
    const float* vec = X + (size_t(t) * size_t(n_src_h) + size_t(sh)) * size_t(head_dim);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = vec[i];
        ss += v * v;
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned stride = 128u; stride > 0u; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sdata[0] / float(head_dim) + eps);

    if (!apply_rope) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float v = vec[i] * inv;
            float out = W ? (v * W[i]) : v;
            for (int g = 0; g < group; ++g) {
                const int dh = sh * group + g;
                const size_t dst_off = (size_t(b * n_dst_h + dh) * size_t(L) + size_t(pos)) * size_t(head_dim) + size_t(i);
                Y_bh[dst_off] = out;
            }
        }
        return;
    }

    const int half = head_dim >> 1;
    const float* cs = rope_cos + size_t(pos) * size_t(half);
    const float* sn = rope_sin + size_t(pos) * size_t(half);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = vec[i] * inv * W[i];
        float x1 = vec[i + half] * inv * W[i + half];
        float c = cs[i];
        float s = sn[i];
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        for (int g = 0; g < group; ++g) {
            const int dh = sh * group + g;
            const size_t base = (size_t(b * n_dst_h + dh) * size_t(L) + size_t(pos)) * size_t(head_dim);
            Y_bh[base + size_t(i)] = r0;
            Y_bh[base + size_t(i + half)] = r1;
        }
    }
}

// Transpose [B * nq, L, hd] -> [B * L, nq * hd]
__global__ void k_bhsd_to_bshd(const float* __restrict__ O_bh,
                               float* __restrict__ Ctx,
                               int B, int L, int nq, int head_dim) {
    const int t = blockIdx.x;
    const int qh = blockIdx.y;
    const int T = B * L;
    if (t >= T || qh >= nq) return;
    const int b = t / L;
    const int pos = t - b * L;
    const float* src = O_bh + (size_t(b * nq + qh) * size_t(L) + size_t(pos)) * size_t(head_dim);
    float* dst = Ctx + (size_t(t) * size_t(nq) + size_t(qh)) * size_t(head_dim);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Batched Zero-Scratch Masked Row Softmax for Strided-Batched SGEMM S[h_count, Mq, Mk]
// Enforces BOTH symmetric SWA (|qi - kj| <= half_swa) AND exact padding mask (kj < valid_lens[b])!
// Grid = (Mq, h_count), Block = 256. ScratchSize == 0!
__global__ void k_masked_row_softmax_batched_f32(float* __restrict__ S,
                                                 const int32_t* __restrict__ valid_lens,
                                                 int b0, int nq, int Mq, int Mk,
                                                 int q0, int k0, int half_swa) {
    const int r = blockIdx.x;
    const int bh = blockIdx.y;
    if (r >= Mq) return;

    const int b = b0 + (bh / nq);
    const int vlen = valid_lens[b];
    const int qi = q0 + r;
    float* row = S + (size_t(bh) * size_t(Mq) + size_t(r)) * size_t(Mk);

    if (qi >= vlen) {
        for (int c = int(threadIdx.x); c < Mk; c += int(blockDim.x)) row[c] = 0.0f;
        return;
    }

    const int j_lo = (half_swa > 0) ? max(0, qi - half_swa) : 0;
    const int j_hi = (half_swa > 0) ? min(vlen, qi + half_swa + 1) : vlen;
    const int c_beg = max(0, j_lo - k0);
    const int c_end = min(Mk, max(0, j_hi - k0));

    float lmax = -1e30f;
    for (int c = c_beg + int(threadIdx.x); c < c_end; c += int(blockDim.x)) {
        lmax = fmaxf(lmax, row[c]);
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = lmax;
    __syncthreads();
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (threadIdx.x < st) sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + st]);
        __syncthreads();
    }
    const float rmax = sdata[0];
    __syncthreads();

    for (int c = int(threadIdx.x); c < c_beg; c += int(blockDim.x)) row[c] = 0.0f;
    for (int c = c_end + int(threadIdx.x); c < Mk; c += int(blockDim.x)) row[c] = 0.0f;

    float lsum = 0.0f;
    for (int c = c_beg + int(threadIdx.x); c < c_end; c += int(blockDim.x)) {
        float w = expf(row[c] - rmax);
        row[c] = w;
        lsum += w;
    }
    sdata[threadIdx.x] = lsum;
    __syncthreads();
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (threadIdx.x < st) sdata[threadIdx.x] += sdata[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = (sdata[0] > 0.0f) ? (1.0f / sdata[0]) : 0.0f;
    for (int c = c_beg + int(threadIdx.x); c < c_end; c += int(blockDim.x)) {
        row[c] *= inv;
    }
}

// Single-head Vision Masked Softmax (full bidirectional, no padding)
__global__ void k_vis_row_softmax_f32(float* __restrict__ S, int Np) {
    const int r = blockIdx.x;
    if (r >= Np) return;
    float* row = S + size_t(r) * size_t(Np);
    float lmax = -1e30f;
    for (int c = int(threadIdx.x); c < Np; c += int(blockDim.x)) lmax = fmaxf(lmax, row[c]);
    __shared__ float sdata[256];
    sdata[threadIdx.x] = lmax;
    __syncthreads();
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (threadIdx.x < st) sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + st]);
        __syncthreads();
    }
    const float rmax = sdata[0];
    __syncthreads();
    float lsum = 0.0f;
    for (int c = int(threadIdx.x); c < Np; c += int(blockDim.x)) {
        float w = expf(row[c] - rmax);
        row[c] = w;
        lsum += w;
    }
    sdata[threadIdx.x] = lsum;
    __syncthreads();
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (threadIdx.x < st) sdata[threadIdx.x] += sdata[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = (sdata[0] > 0.0f) ? (1.0f / sdata[0]) : 0.0f;
    for (int c = int(threadIdx.x); c < Np; c += int(blockDim.x)) row[c] *= inv;
}

// Vision Head RMSNorm + 2D NEOX RoPE (head_dim = 64, 12 heads, rope_theta = 100.0f)
__global__ void k_vis_head_norm_rope_2d(float* __restrict__ X,
                                        const float* __restrict__ W,
                                        int Np, int px, int Hv, float eps, int apply_rope) {
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (p >= Np || h >= Hv) return;
    float* vec = X + (size_t(p) * size_t(Hv) + size_t(h)) * 64u;

    __shared__ float sbuf[64];
    float v = vec[d];
    sbuf[d] = v * v;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (d < st) sbuf[d] += sbuf[d + st];
        __syncthreads();
    }
    const float inv = rsqrtf(sbuf[0] / 64.0f + eps);
    float normed = W ? (v * inv * W[d]) : (v * inv);
    if (!apply_rope) {
        vec[d] = normed;
        return;
    }
    sbuf[d] = normed;
    __syncthreads();

    const int gx = p % px;
    const int gy = p / px;
    if (d < 16) {
        const float inv_f = powf(100.0f, -float(2 * d) / 32.0f);
        const float ang = float(gx) * inv_f;
        float c = cosf(ang), s = sinf(ang);
        float x0 = sbuf[d], x1 = sbuf[d + 16];
        vec[d]      = x0 * c - x1 * s;
        vec[d + 16] = x0 * s + x1 * c;
    } else if (d >= 32 && d < 48) {
        const int i = d - 32;
        const float inv_f = powf(100.0f, -float(2 * i) / 32.0f);
        const float ang = float(gy) * inv_f;
        float c = cosf(ang), s = sinf(ang);
        float y0 = sbuf[32 + i], y1 = sbuf[48 + i];
        vec[32 + i] = y0 * c - y1 * s;
        vec[48 + i] = y0 * s + y1 * c;
    }
}

__global__ void k_vis_flash_attn_f32(const float* __restrict__ Q,
                                     const float* __restrict__ K,
                                     const float* __restrict__ V,
                                     float* __restrict__ Out,
                                     int Np, int Hv) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (i >= Np || h >= Hv) return;
    const int stride = Hv * 64;
    const float* qi = Q + size_t(i) * size_t(stride) + size_t(h) * 64u;
    float* oi = Out + size_t(i) * size_t(stride) + size_t(h) * 64u;

    const float qv = qi[d];
    float ov = 0.0f, m_max = -1e30f, l_sum = 0.0f;
    __shared__ float sbuf[64];
    for (int j = 0; j < Np; ++j) {
        const float* kj = K + size_t(j) * size_t(stride) + size_t(h) * 64u;
        sbuf[d] = qv * kj[d];
        __syncthreads();
        for (int st = 32; st > 0; st >>= 1) {
            if (d < st) sbuf[d] += sbuf[d + st];
            __syncthreads();
        }
        float score = sbuf[0];
        __syncthreads();
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float w = expf(score - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;
        const float* vj = V + size_t(j) * size_t(stride) + size_t(h) * 64u;
        ov = ov * alpha + w * vj[d];
    }
    oi[d] = (l_sum > 0.0f) ? (ov / l_sum) : 0.0f;
}

__global__ void k_vis_pool3x3_rmsnorm(const float* __restrict__ H,
                                      float* __restrict__ Pooled,
                                      int px, int ox, int oy, int Dv, float eps) {
    const int s = blockIdx.x;
    const int Ns = ox * oy;
    if (s >= Ns) return;
    const int x = s % ox;
    const int y = s / ox;
    const float scale = sqrtf(float(Dv)) / 9.0f;
    float* dst = Pooled + size_t(s) * size_t(Dv);

    float ss = 0.0f;
    for (int d = threadIdx.x; d < Dv; d += blockDim.x) {
        float acc = 0.0f;
        for (int dy = 0; dy < 3; ++dy)
            for (int dx = 0; dx < 3; ++dx)
                acc += H[size_t((y * 3 + dy) * px + (x * 3 + dx)) * size_t(Dv) + size_t(d)];
        float v = acc * scale;
        dst[d] = v;
        ss += v * v;
    }
    __shared__ float sdata[256];
    sdata[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (threadIdx.x < st) sdata[threadIdx.x] += sdata[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = rsqrtf(sdata[0] / float(Dv) + eps);
    for (int d = threadIdx.x; d < Dv; d += blockDim.x) dst[d] *= inv;
}

// On-Device Masked FP64 Kahan Mean Pool over padded [B, L, D] using valid_lens[b]
// Grid = B, Block = 256. ScratchSize == 0!
__global__ void k_padded_mean_pool_fp64(const float* __restrict__ NormH,
                                        const int32_t* __restrict__ valid_lens,
                                        float* __restrict__ Pooled,
                                        int B, int L, int D) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int vlen = max(1, min(L, valid_lens[b]));
    const float* base = NormH + size_t(b) * size_t(L) * size_t(D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        double sum = 0.0, c = 0.0;
        for (int s = 0; s < vlen; ++s) {
            double v = double(base[size_t(s) * size_t(D) + size_t(d)]);
            double y = v - c;
            double ns = sum + y;
            c = (ns - sum) - y;
            sum = ns;
        }
        Pooled[size_t(b) * size_t(D) + size_t(d)] = float(sum / double(vlen));
    }
}

// 100% On-Device Matryoshka Post-Slice FP64 L2 Normalization ({768, 512, 256}) + NaN/Inf Audit!
// Grid = B, Block = 256. ScratchSize == 0!
__global__ void k_mrl_l2_norm_fp64(const float* __restrict__ Raw768,
                                   float* __restrict__ Out768,
                                   float* __restrict__ Out512,
                                   float* __restrict__ Out256,
                                   int32_t* __restrict__ NanCounts,
                                   int B) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const float* r = Raw768 + size_t(b) * 768u;
    const int tid = threadIdx.x; // 0..255

    const float v0 = r[tid];
    const float v1 = r[tid + 256];
    const float v2 = r[tid + 512];

    int bad = (!isfinite(v0)) + (!isfinite(v1)) + (!isfinite(v2));
    __shared__ double s256[256], s512[256], s768[256];
    __shared__ int sbad[256];
    const double d0 = double(v0) * double(v0);
    const double d1 = double(v1) * double(v1);
    const double d2 = double(v2) * double(v2);
    s256[tid] = d0;
    s512[tid] = d0 + d1;
    s768[tid] = d0 + d1 + d2;
    sbad[tid] = bad;
    __syncthreads();

    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (static_cast<unsigned>(tid) < st) {
            s256[tid] += s256[tid + st];
            s512[tid] += s512[tid + st];
            s768[tid] += s768[tid + st];
            sbad[tid] += sbad[tid + st];
        }
        __syncthreads();
    }
    const double inv256 = (s256[0] > 0.0) ? (1.0 / sqrt(s256[0])) : 0.0;
    const double inv512 = (s512[0] > 0.0) ? (1.0 / sqrt(s512[0])) : 0.0;
    const double inv768 = (s768[0] > 0.0) ? (1.0 / sqrt(s768[0])) : 0.0;

    float* o256 = Out256 + size_t(b) * 256u;
    float* o512 = Out512 + size_t(b) * 512u;
    float* o768 = Out768 + size_t(b) * 768u;

    o256[tid] = float(double(v0) * inv256);
    o512[tid] = float(double(v0) * inv512);
    o512[tid + 256] = float(double(v1) * inv512);
    o768[tid] = float(double(v0) * inv768);
    o768[tid + 256] = float(double(v1) * inv768);
    o768[tid + 512] = float(double(v2) * inv768);
    if (tid == 0) NanCounts[b] = sbad[0];
}

// On-Device Multimodal Token Scatter (merges on-device text embeddings + on-device vision soft tokens)
__global__ void k_copy_f32_rows(const float* __restrict__ src, float* __restrict__ dst, int rows, int D) {
    const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t tot = size_t(rows) * size_t(D);
    if (idx < tot) dst[idx] = src[idx];
}

} // namespace

// ============================================================================
// HipGfx906Encoder::Impl (100% On-Device MI50, ZERO CPU Neural Fallback!)
// ============================================================================

struct HipGfx906Encoder::Impl {
    int dev_id = 0;
    int max_toks = 32768;
    int vocab_size = 262144;
    hipStream_t stream = nullptr;
    rocblas_handle blas = nullptr;

    EgModelConfig cfg;
    GgufFile owned_text_gguf;
    GgufFile owned_mm_gguf;
    EgTokenizer owned_tok;
    const EgTokenizer* tok = nullptr;
    bool has_vision = false;

    std::vector<void*> allocs;
    std::vector<void*> host_pinned;

    template <typename T>
    T* dev_alloc(size_t count) {
        T* p = nullptr;
        hip_chk(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
        allocs.push_back(p);
        return p;
    }
    template <typename T>
    T* pinned_alloc(size_t count) {
        T* p = nullptr;
        hip_chk(hipHostMalloc(&p, count * sizeof(T), hipHostMallocDefault), "hipHostMalloc");
        host_pinned.push_back(p);
        return p;
    }
    float* upload_f32(const GgufTensor& t) {
        auto v = t.to_f32();
        float* d = dev_alloc<float>(v.size());
        hip_chk(hipMemcpy(d, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice), t.name.c_str());
        return d;
    }

    // On-device weights (token table BF16 = 256 MiB + 24L FP32 = 540 MiB + vision FP32 = 730 MiB)
    uint16_t* d_tok_embd_bf16 = nullptr;
    float* d_ple_model_proj = nullptr;
    float* d_ple_proj_norm = nullptr;
    float* d_output_norm = nullptr;
    float* d_output_w = nullptr;
    float* d_rope_cos_swa = nullptr;
    float* d_rope_sin_swa = nullptr;
    float* d_rope_cos_full = nullptr;
    float* d_rope_sin_full = nullptr;

    struct DevTextLayer {
        float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm;
        float *q_norm, *k_norm, *ple_post_norm;
        float *wq, *wk, *wv, *wo;
        float *ffn_gate, *ffn_up, *ffn_down;
        float *ple_gate, *ple_proj;
        float layer_scale = 1.0f;
    };
    std::vector<DevTextLayer> layers;

    // On-device vision weights (ZERO host Conv2D!)
    float* d_v_patch_embd = nullptr;
    float* d_v_pos_embd = nullptr;
    float* d_mm_input_proj = nullptr;
    struct DevVisLayer {
        float *ln1, *ln2, *attn_post_norm, *ffn_post_norm;
        float *q_norm, *k_norm;
        float *wq, *wk, *wv, *wo;
        float *ffn_gate, *ffn_up, *ffn_down;
    };
    std::vector<DevVisLayer> v_layers;

    // Reusable activation scratch buffers on MI50 (zero per-call hipMalloc!)
    static constexpr int kMaxBatch = 128;
    static constexpr size_t kAttnSElems = 8192u * 8192u; // 256 MiB
    float* d_h = nullptr;
    float* d_ple = nullptr;
    float* d_norm = nullptr;
    float* d_Q = nullptr;
    float* d_K = nullptr;
    float* d_V = nullptr;
    float* d_Q_bh = nullptr;
    float* d_K_bh = nullptr;
    float* d_V_bh = nullptr;
    float* d_O_bh = nullptr;
    float* d_ctx = nullptr;
    float* d_out = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    float* d_ple_g = nullptr;
    float* d_pooled = nullptr;
    float* d_raw768 = nullptr;
    float* d_out768 = nullptr;
    float* d_out512 = nullptr;
    float* d_out256 = nullptr;
    float* d_attn_S = nullptr;
    int32_t* d_tok_ids = nullptr;
    int32_t* d_valid_lens = nullptr;
    int32_t* d_nan_counts = nullptr;

    // Pinned host staging buffers for zero-stall DMA
    int32_t* hp_tok_ids = nullptr;
    int32_t* hp_valid_lens = nullptr;
    float* hp_out768 = nullptr;
    float* hp_out512 = nullptr;
    float* hp_out256 = nullptr;
    int32_t* hp_nan_counts = nullptr;

    // Vision scratch (up to 10,080 patches = 1,120 soft tokens * 9)
    static constexpr int kMaxVisPatches = 10080;
    static constexpr size_t kMaxImgFloats = 3u * 10080u * 256u; // ~31 MiB
    float* d_vimg = nullptr;
    float* d_vh = nullptr;
    float* d_vnorm = nullptr;
    float* d_vQ = nullptr;
    float* d_vK = nullptr;
    float* d_vV = nullptr;
    float* d_vctx = nullptr;
    float* d_vout = nullptr;
    float* d_vgate = nullptr;
    float* d_vup = nullptr;
    float* d_vpool = nullptr;
    float* d_vsoft = nullptr;

    ~Impl() {
        (void)hipSetDevice(dev_id);
        for (void* p : host_pinned) (void)hipHostFree(p);
        for (void* p : allocs) (void)hipFree(p);
        if (blas) (void)rocblas_destroy_handle(blas);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void sgemm_tn(const float* d_X, const float* d_W, float* d_Y, int T, int K, int N) {
        const float alpha = 1.0f, beta = 0.0f;
        blas_chk(rocblas_sgemm(blas,
                               rocblas_operation_transpose,
                               rocblas_operation_none,
                               N, T, K,
                               &alpha,
                               d_W, K,
                               d_X, K,
                               &beta,
                               d_Y, N),
                 "rocblas_sgemm");
    }

    void init_on_device(int device_id,
                        const GgufFile& text_gguf,
                        const GgufFile* mm_gguf,
                        const EgTokenizer* tok_ptr,
                        int max_batch_tokens) {
        dev_id = device_id;
        max_toks = std::max(8192, max_batch_tokens);
        tok = tok_ptr;
        vocab_size = static_cast<int>(tok->vocab_size());
        hip_chk(hipSetDevice(dev_id), "hipSetDevice");
        hip_chk(hipStreamCreate(&stream), "hipStreamCreate");
        blas_chk(rocblas_create_handle(&blas), "rocblas_create_handle");
        blas_chk(rocblas_set_stream(blas, stream), "rocblas_set_stream");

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
            cfg.is_swa[static_cast<size_t>(l)] = (swa_pat[static_cast<size_t>(l)] != 0);
            cfg.n_kv_heads[static_cast<size_t>(l)] = kv_arr[static_cast<size_t>(l)];
        }

        // Upload token_embd.weight [262144 x 512 BF16] = 256 MiB ONCE to MI50 HBM2 -> ZERO host gather!
        const auto& te = text_gguf.at("token_embd.weight");
        d_tok_embd_bf16 = dev_alloc<uint16_t>(te.nelems());
        hip_chk(hipMemcpy(d_tok_embd_bf16, te.as_bf16(), te.nelems() * 2u, hipMemcpyHostToDevice), "tok_embd");

        d_ple_model_proj = upload_f32(text_gguf.at("per_layer_model_proj.weight"));
        d_ple_proj_norm = upload_f32(text_gguf.at("per_layer_proj_norm.weight"));
        d_output_norm = upload_f32(text_gguf.at("output_norm.weight"));
        d_output_w = upload_f32(text_gguf.at("output.weight"));

        constexpr int kMaxPos = 8192;
        {
            const int hs = cfg.head_dim_swa / 2;
            std::vector<float> cs(size_t(kMaxPos) * size_t(hs)), sn(size_t(kMaxPos) * size_t(hs));
            for (int p = 0; p < kMaxPos; ++p)
                for (int i = 0; i < hs; ++i) {
                    double ang = double(p) / std::pow(double(cfg.rope_base_swa), double(2 * i) / double(cfg.head_dim_swa));
                    cs[size_t(p) * size_t(hs) + size_t(i)] = float(std::cos(ang));
                    sn[size_t(p) * size_t(hs) + size_t(i)] = float(std::sin(ang));
                }
            d_rope_cos_swa = dev_alloc<float>(cs.size());
            d_rope_sin_swa = dev_alloc<float>(sn.size());
            hip_chk(hipMemcpy(d_rope_cos_swa, cs.data(), cs.size() * 4, hipMemcpyHostToDevice), "rope_swa");
            hip_chk(hipMemcpy(d_rope_sin_swa, sn.data(), sn.size() * 4, hipMemcpyHostToDevice), "rope_swa");
        }
        {
            const int hf = cfg.head_dim_full / 2;
            std::vector<float> cs(size_t(kMaxPos) * size_t(hf)), sn(size_t(kMaxPos) * size_t(hf));
            for (int p = 0; p < kMaxPos; ++p)
                for (int i = 0; i < hf; ++i) {
                    double ang = double(p) / std::pow(double(cfg.rope_base_full), double(2 * i) / double(cfg.head_dim_full));
                    cs[size_t(p) * size_t(hf) + size_t(i)] = float(std::cos(ang));
                    sn[size_t(p) * size_t(hf) + size_t(i)] = float(std::sin(ang));
                }
            d_rope_cos_full = dev_alloc<float>(cs.size());
            d_rope_sin_full = dev_alloc<float>(sn.size());
            hip_chk(hipMemcpy(d_rope_cos_full, cs.data(), cs.size() * 4, hipMemcpyHostToDevice), "rope_full");
            hip_chk(hipMemcpy(d_rope_sin_full, sn.data(), sn.size() * 4, hipMemcpyHostToDevice), "rope_full");
        }

        layers.resize(static_cast<size_t>(cfg.n_layers));
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& L = layers[static_cast<size_t>(l)];
            L.attn_norm      = upload_f32(text_gguf.at(p + "attn_norm.weight"));
            L.post_attn_norm = upload_f32(text_gguf.at(p + "post_attention_norm.weight"));
            L.ffn_norm       = upload_f32(text_gguf.at(p + "ffn_norm.weight"));
            L.post_ffn_norm  = upload_f32(text_gguf.at(p + "post_ffw_norm.weight"));
            L.q_norm         = upload_f32(text_gguf.at(p + "attn_q_norm.weight"));
            L.k_norm         = upload_f32(text_gguf.at(p + "attn_k_norm.weight"));
            L.ple_post_norm  = upload_f32(text_gguf.at(p + "post_norm.weight"));
            L.wq             = upload_f32(text_gguf.at(p + "attn_q.weight"));
            L.wk             = upload_f32(text_gguf.at(p + "attn_k.weight"));
            L.wv             = upload_f32(text_gguf.at(p + "attn_v.weight"));
            L.wo             = upload_f32(text_gguf.at(p + "attn_output.weight"));
            L.ffn_gate       = upload_f32(text_gguf.at(p + "ffn_gate.weight"));
            L.ffn_up         = upload_f32(text_gguf.at(p + "ffn_up.weight"));
            L.ffn_down       = upload_f32(text_gguf.at(p + "ffn_down.weight"));
            L.ple_gate       = upload_f32(text_gguf.at(p + "inp_gate.weight"));
            L.ple_proj       = upload_f32(text_gguf.at(p + "proj.weight"));
            L.layer_scale    = text_gguf.at(p + "layer_output_scale.weight").as_f32()[0];
        }

        // Reusable on-device activations (~3.6 GiB at max_toks=32768 -> fits comfortably on 16/32 GiB MI50!)
        d_h      = dev_alloc<float>(size_t(max_toks) * 512u);
        d_ple    = dev_alloc<float>(size_t(max_toks) * size_t(cfg.n_layers * 512));
        d_norm   = dev_alloc<float>(size_t(max_toks) * 512u);
        d_Q      = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_K      = dev_alloc<float>(size_t(max_toks) * 512u);
        d_V      = dev_alloc<float>(size_t(max_toks) * 512u);
        d_Q_bh   = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_K_bh   = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_V_bh   = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_O_bh   = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_ctx    = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_out    = dev_alloc<float>(size_t(max_toks) * 512u);
        d_gate   = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_up     = dev_alloc<float>(size_t(max_toks) * 2048u);
        d_ple_g  = dev_alloc<float>(size_t(max_toks) * 512u);
        d_pooled = dev_alloc<float>(size_t(kMaxBatch) * 512u);
        d_raw768 = dev_alloc<float>(size_t(kMaxBatch) * 768u);
        d_out768 = dev_alloc<float>(size_t(kMaxBatch) * 768u);
        d_out512 = dev_alloc<float>(size_t(kMaxBatch) * 512u);
        d_out256 = dev_alloc<float>(size_t(kMaxBatch) * 256u);
        d_attn_S = dev_alloc<float>(kAttnSElems);
        d_tok_ids    = dev_alloc<int32_t>(size_t(max_toks));
        d_valid_lens = dev_alloc<int32_t>(size_t(kMaxBatch));
        d_nan_counts = dev_alloc<int32_t>(size_t(kMaxBatch));

        hp_tok_ids    = pinned_alloc<int32_t>(size_t(max_toks));
        hp_valid_lens = pinned_alloc<int32_t>(size_t(kMaxBatch));
        hp_out768     = pinned_alloc<float>(size_t(kMaxBatch) * 768u);
        hp_out512     = pinned_alloc<float>(size_t(kMaxBatch) * 512u);
        hp_out256     = pinned_alloc<float>(size_t(kMaxBatch) * 256u);
        hp_nan_counts = pinned_alloc<int32_t>(size_t(kMaxBatch));

        has_vision = false;
        if (mm_gguf && mm_gguf->has("mm.input_projection.weight")) {
            cfg.v_layers = static_cast<int>(mm_gguf->get_u32("clip.vision.block_count", 16));
            cfg.v_dim = static_cast<int>(mm_gguf->get_u32("clip.vision.embedding_length", 768));
            cfg.v_ffn_dim = static_cast<int>(mm_gguf->get_u32("clip.vision.feed_forward_length", 3072));
            cfg.v_heads = static_cast<int>(mm_gguf->get_u32("clip.vision.attention.head_count", 12));
            cfg.v_head_dim = cfg.v_dim / cfg.v_heads;
            cfg.v_pos_size = static_cast<int>(mm_gguf->at("v.position_embd.weight").ne[1]);
            cfg.v_eps = mm_gguf->get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

            d_v_patch_embd = upload_f32(mm_gguf->at("v.patch_embd.weight"));
            d_v_pos_embd = upload_f32(mm_gguf->at("v.position_embd.weight"));
            d_mm_input_proj = upload_f32(mm_gguf->at("mm.input_projection.weight"));

            v_layers.resize(static_cast<size_t>(cfg.v_layers));
            for (int l = 0; l < cfg.v_layers; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                auto& V = v_layers[static_cast<size_t>(l)];
                V.ln1           = upload_f32(mm_gguf->at(p + "ln1.weight"));
                V.ln2           = upload_f32(mm_gguf->at(p + "ln2.weight"));
                V.attn_post_norm= upload_f32(mm_gguf->at(p + "attn_post_norm.weight"));
                V.ffn_post_norm = upload_f32(mm_gguf->at(p + "ffn_post_norm.weight"));
                V.q_norm        = upload_f32(mm_gguf->at(p + "attn_q_norm.weight"));
                V.k_norm        = upload_f32(mm_gguf->at(p + "attn_k_norm.weight"));
                V.wq            = upload_f32(mm_gguf->at(p + "attn_q.weight"));
                V.wk            = upload_f32(mm_gguf->at(p + "attn_k.weight"));
                V.wv            = upload_f32(mm_gguf->at(p + "attn_v.weight"));
                V.wo            = upload_f32(mm_gguf->at(p + "attn_out.weight"));
                V.ffn_gate      = upload_f32(mm_gguf->at(p + "ffn_gate.weight"));
                V.ffn_up        = upload_f32(mm_gguf->at(p + "ffn_up.weight"));
                V.ffn_down      = upload_f32(mm_gguf->at(p + "ffn_down.weight"));
            }
            d_vimg  = dev_alloc<float>(kMaxImgFloats);
            d_vh    = dev_alloc<float>(size_t(kMaxVisPatches) * 768u);
            d_vnorm = dev_alloc<float>(size_t(kMaxVisPatches) * 768u);
            d_vQ    = dev_alloc<float>(size_t(kMaxVisPatches) * 768u);
            d_vK    = dev_alloc<float>(size_t(kMaxVisPatches) * 768u);
            d_vV    = dev_alloc<float>(size_t(kMaxVisPatches) * 768u);
            d_vctx  = dev_alloc<float>(size_t(kMaxVisPatches) * 768u);
            d_vout  = dev_alloc<float>(size_t(kMaxVisPatches) * 768u);
            d_vgate = dev_alloc<float>(size_t(kMaxVisPatches) * 3072u);
            d_vup   = dev_alloc<float>(size_t(kMaxVisPatches) * 3072u);
            d_vpool = dev_alloc<float>(size_t(kMaxVisPatches / 9 + 16) * 768u);
            d_vsoft = dev_alloc<float>(size_t(kMaxVisPatches / 9 + 16) * 512u);
            has_vision = true;
        }
        hip_chk(hipStreamSynchronize(stream), "init_sync");
    }

    // Core 100% On-Device 24L Forward Pass on d_h[B, L, D] with valid_lens[B]
    // ZERO host round-trips during layers 0..23; returns unit-normalized MRL 768d/512d/256d!
    int forward_on_device_batched(int B, int L, float* out768, float* out512, float* out256) {
        const int T = B * L;
        const int D = cfg.hidden_dim;
        const int F = cfg.ffn_dim;
        const int NL = cfg.n_layers;
        const int nq = cfg.n_q_heads;

        // 1. PLE projection + norm (100% on-device)
        sgemm_tn(d_h, d_ple_model_proj, d_ple, T, D, NL * cfg.ple_dim);
        hipLaunchKernelGGL(k_rms_norm_f32, dim3(T * NL), dim3(256), 0, stream,
                           d_ple, d_ple_proj_norm, d_ple, T * NL, cfg.ple_dim,
                           cfg.rms_eps, 1.0f / std::sqrt(float(D)));

        const float one = 1.0f, zero = 0.0f;

        // 2. 24 Transformer layers (100% on-device, strided-batched attention!)
        for (int l = 0; l < NL; ++l) {
            const auto& Lay = layers[static_cast<size_t>(l)];
            const bool swa = cfg.is_swa[static_cast<size_t>(l)];
            const int hd = swa ? cfg.head_dim_swa : cfg.head_dim_full;
            const int nkv = cfg.n_kv_heads[static_cast<size_t>(l)];
            const int qd = nq * hd;
            const int kvd = nkv * hd;
            const int half_swa = swa ? (cfg.swa_window / 2) : 0;

            hipLaunchKernelGGL(k_rms_norm_f32, dim3(T), dim3(256), 0, stream,
                               d_h, Lay.attn_norm, d_norm, T, D, cfg.rms_eps, 1.0f);

            sgemm_tn(d_norm, Lay.wq, d_Q, T, D, qd);
            sgemm_tn(d_norm, Lay.wk, d_K, T, D, kvd);
            sgemm_tn(d_norm, Lay.wv, d_V, T, D, kvd);

            const float* rcos = swa ? d_rope_cos_swa : d_rope_cos_full;
            const float* rsin = swa ? d_rope_sin_swa : d_rope_sin_full;

            // Fused head RMSNorm + NEOX RoPE + GQA broadcast transpose -> [B * nq, L, hd]
            hipLaunchKernelGGL(k_head_norm_rope_to_bhsd, dim3(T, nq), dim3(256), 0, stream,
                               d_Q, Lay.q_norm, rcos, rsin, d_Q_bh, B, L, nq, nq, hd, cfg.rms_eps, 1);
            hipLaunchKernelGGL(k_head_norm_rope_to_bhsd, dim3(T, nkv), dim3(256), 0, stream,
                               d_K, Lay.k_norm, rcos, rsin, d_K_bh, B, L, nkv, nq, hd, cfg.rms_eps, 1);
            hipLaunchKernelGGL(k_head_norm_rope_to_bhsd, dim3(T, nkv), dim3(256), 0, stream,
                               d_V, nullptr, rcos, rsin, d_V_bh, B, L, nkv, nq, hd, cfg.rms_eps, 0);

            const rocblas_stride stride_h = static_cast<rocblas_stride>(size_t(L) * size_t(hd));

            if (half_swa > 0 && L > 1024) {
                // Block-banded SWA (kTile = 512, Mk <= 1536) strided-batched across ALL B * nq heads!
                constexpr int kTile = 512;
                const size_t elems_per_seq_tile = size_t(nq) * size_t(kTile) * size_t(kTile + 2 * half_swa);
                const int b_step = std::max(1, std::min(B, static_cast<int>(kAttnSElems / std::max<size_t>(1, elems_per_seq_tile))));
                for (int b0 = 0; b0 < B; b0 += b_step) {
                    const int bc = std::min(b_step, B - b0);
                    const int h_cnt = bc * nq;
                    for (int q0 = 0; q0 < L; q0 += kTile) {
                        const int q1 = std::min(L, q0 + kTile);
                        const int Mq = q1 - q0;
                        const int k0 = std::max(0, q0 - half_swa);
                        const int k1 = std::min(L, q1 - 1 + half_swa + 1);
                        const int Mk = k1 - k0;
                        const rocblas_stride stride_s = static_cast<rocblas_stride>(size_t(Mq) * size_t(Mk));
                        const float* q_ptr = d_Q_bh + size_t(b0 * nq) * size_t(L) * size_t(hd) + size_t(q0) * size_t(hd);
                        const float* k_ptr = d_K_bh + size_t(b0 * nq) * size_t(L) * size_t(hd) + size_t(k0) * size_t(hd);
                        const float* v_ptr = d_V_bh + size_t(b0 * nq) * size_t(L) * size_t(hd) + size_t(k0) * size_t(hd);
                        float* o_ptr = d_O_bh + size_t(b0 * nq) * size_t(L) * size_t(hd) + size_t(q0) * size_t(hd);

                        blas_chk(rocblas_sgemm_strided_batched(
                                     blas, rocblas_operation_transpose, rocblas_operation_none,
                                     Mk, Mq, hd, &one,
                                     k_ptr, hd, stride_h,
                                     q_ptr, hd, stride_h,
                                     &zero, d_attn_S, Mk, stride_s, h_cnt),
                                 "swa_batched_qkt");
                        hipLaunchKernelGGL(k_masked_row_softmax_batched_f32, dim3(Mq, h_cnt), dim3(256), 0, stream,
                                           d_attn_S, d_valid_lens, b0, nq, Mq, Mk, q0, k0, half_swa);
                        blas_chk(rocblas_sgemm_strided_batched(
                                     blas, rocblas_operation_none, rocblas_operation_none,
                                     hd, Mq, Mk, &one,
                                     v_ptr, hd, stride_h,
                                     d_attn_S, Mk, stride_s,
                                     &zero, o_ptr, hd, stride_h, h_cnt),
                                 "swa_batched_pv");
                    }
                }
            } else {
                // Full bidirectional (or short SWA L <= 1024): strided-batched across B_chunk * nq heads!
                const size_t ll = size_t(L) * size_t(L);
                const int max_h = std::max(1, static_cast<int>(kAttnSElems / std::max<size_t>(1, ll)));
                const int total_h = B * nq;
                const rocblas_stride stride_s = static_cast<rocblas_stride>(ll);
                if (max_h >= nq) {
                    const int b_step = std::max(1, std::min(B, max_h / nq));
                    for (int b0 = 0; b0 < B; b0 += b_step) {
                        const int bc = std::min(b_step, B - b0);
                        const int h_cnt = bc * nq;
                        const size_t h_off = size_t(b0 * nq) * size_t(L) * size_t(hd);
                        blas_chk(rocblas_sgemm_strided_batched(
                                     blas, rocblas_operation_transpose, rocblas_operation_none,
                                     L, L, hd, &one,
                                     d_K_bh + h_off, hd, stride_h,
                                     d_Q_bh + h_off, hd, stride_h,
                                     &zero, d_attn_S, L, stride_s, h_cnt),
                                 "full_batched_qkt");
                        hipLaunchKernelGGL(k_masked_row_softmax_batched_f32, dim3(L, h_cnt), dim3(256), 0, stream,
                                           d_attn_S, d_valid_lens, b0, nq, L, L, 0, 0, half_swa);
                        blas_chk(rocblas_sgemm_strided_batched(
                                     blas, rocblas_operation_none, rocblas_operation_none,
                                     hd, L, L, &one,
                                     d_V_bh + h_off, hd, stride_h,
                                     d_attn_S, L, stride_s,
                                     &zero, d_O_bh + h_off, hd, stride_h, h_cnt),
                                 "full_batched_pv");
                    }
                } else {
                    // Ultra-long L > 4096: run 1 head at a time (still 100% on-device rocBLAS SGEMM!)
                    for (int h = 0; h < total_h; ++h) {
                        const int b0 = h / nq;
                        const size_t h_off = size_t(h) * size_t(L) * size_t(hd);
                        blas_chk(rocblas_sgemm(blas, rocblas_operation_transpose, rocblas_operation_none,
                                               L, L, hd, &one, d_K_bh + h_off, hd, d_Q_bh + h_off, hd,
                                               &zero, d_attn_S, L),
                                 "long_qkt");
                        hipLaunchKernelGGL(k_masked_row_softmax_batched_f32, dim3(L, 1), dim3(256), 0, stream,
                                           d_attn_S, d_valid_lens, b0, 1, L, L, 0, 0, half_swa);
                        blas_chk(rocblas_sgemm(blas, rocblas_operation_none, rocblas_operation_none,
                                               hd, L, L, &one, d_V_bh + h_off, hd, d_attn_S, L,
                                               &zero, d_O_bh + h_off, hd),
                                 "long_pv");
                    }
                }
            }

            hipLaunchKernelGGL(k_bhsd_to_bshd, dim3(T, nq), dim3(256), 0, stream,
                               d_O_bh, d_ctx, B, L, nq, hd);

            sgemm_tn(d_ctx, Lay.wo, d_out, T, qd, D);
            hipLaunchKernelGGL(k_post_norm_res_scale, dim3(T), dim3(256), 0, stream,
                               d_h, d_out, Lay.post_attn_norm, T, D, cfg.rms_eps, 1.0f);

            // FFN GeGLU (100% on-device)
            hipLaunchKernelGGL(k_rms_norm_f32, dim3(T), dim3(256), 0, stream,
                               d_h, Lay.ffn_norm, d_norm, T, D, cfg.rms_eps, 1.0f);
            sgemm_tn(d_norm, Lay.ffn_gate, d_gate, T, D, F);
            sgemm_tn(d_norm, Lay.ffn_up, d_up, T, D, F);
            const size_t n_ff = size_t(T) * size_t(F);
            hipLaunchKernelGGL(k_geglu_inplace, dim3(static_cast<unsigned>((n_ff + 255) / 256)), dim3(256), 0, stream,
                               d_gate, d_up, n_ff);
            sgemm_tn(d_gate, Lay.ffn_down, d_out, T, F, D);
            hipLaunchKernelGGL(k_post_norm_res_scale, dim3(T), dim3(256), 0, stream,
                               d_h, d_out, Lay.post_ffn_norm, T, D, cfg.rms_eps, 1.0f);

            // PLE residual + layer_output_scale (100% on-device)
            sgemm_tn(d_h, Lay.ple_gate, d_ple_g, T, D, cfg.ple_dim);
            const size_t n_ple = size_t(T) * size_t(cfg.ple_dim);
            hipLaunchKernelGGL(k_ple_gate_mul, dim3(static_cast<unsigned>((n_ple + 255) / 256)), dim3(256), 0, stream,
                               d_ple_g, d_ple, T, NL, l, cfg.ple_dim);
            sgemm_tn(d_ple_g, Lay.ple_proj, d_out, T, cfg.ple_dim, D);
            hipLaunchKernelGGL(k_post_norm_res_scale, dim3(T), dim3(256), 0, stream,
                               d_h, d_out, Lay.ple_post_norm, T, D, cfg.rms_eps, Lay.layer_scale);
        }

        // 3. Final norm + On-Device FP64 Kahan Masked Mean Pool + 512->768 Proj + On-Device MRL L2 Norm!
        hipLaunchKernelGGL(k_rms_norm_f32, dim3(T), dim3(256), 0, stream,
                           d_h, d_output_norm, d_norm, T, D, cfg.rms_eps, 1.0f);
        hipLaunchKernelGGL(k_padded_mean_pool_fp64, dim3(B), dim3(256), 0, stream,
                           d_norm, d_valid_lens, d_pooled, B, L, D);
        sgemm_tn(d_pooled, d_output_w, d_raw768, B, D, cfg.out_dim);
        hipLaunchKernelGGL(k_mrl_l2_norm_fp64, dim3(B), dim3(256), 0, stream,
                           d_raw768, d_out768, d_out512, d_out256, d_nan_counts, B);

        hip_chk(hipMemcpyAsync(hp_out768, d_out768, size_t(B) * 768u * 4u, hipMemcpyDeviceToHost, stream), "d2h_768");
        hip_chk(hipMemcpyAsync(hp_out512, d_out512, size_t(B) * 512u * 4u, hipMemcpyDeviceToHost, stream), "d2h_512");
        hip_chk(hipMemcpyAsync(hp_out256, d_out256, size_t(B) * 256u * 4u, hipMemcpyDeviceToHost, stream), "d2h_256");
        hip_chk(hipMemcpyAsync(hp_nan_counts, d_nan_counts, size_t(B) * 4u, hipMemcpyDeviceToHost, stream), "d2h_nan");
        hip_chk(hipStreamSynchronize(stream), "sync_out");

        std::memcpy(out768, hp_out768, size_t(B) * 768u * 4u);
        std::memcpy(out512, hp_out512, size_t(B) * 512u * 4u);
        std::memcpy(out256, hp_out256, size_t(B) * 256u * 4u);
        int nans = 0;
        for (int b = 0; b < B; ++b) nans += hp_nan_counts[b];
        return nans;
    }

    int encode_spans(const TokenSpan* spans, int B, float* out768, float* out512, float* out256) {
        if (B <= 0 || B > kMaxBatch) throw std::runtime_error("Invalid MI50 batch size B=" + std::to_string(B));
        hip_chk(hipSetDevice(dev_id), "hipSetDevice");

        int L = 1;
        for (int b = 0; b < B; ++b) L = std::max(L, spans[b].len);
        const int T = B * L;
        if (T > max_toks) throw std::runtime_error("MI50 batch tokens exceed max_toks");

        for (int b = 0; b < B; ++b) {
            const int vl = spans[b].len;
            hp_valid_lens[b] = vl;
            int32_t* dst = hp_tok_ids + size_t(b) * size_t(L);
            if (vl > 0) std::memcpy(dst, spans[b].ptr, size_t(vl) * 4u);
            for (int s = vl; s < L; ++s) dst[s] = 0;
        }
        hip_chk(hipMemcpyAsync(d_tok_ids, hp_tok_ids, size_t(T) * 4u, hipMemcpyHostToDevice, stream), "h2d_tok");
        hip_chk(hipMemcpyAsync(d_valid_lens, hp_valid_lens, size_t(B) * 4u, hipMemcpyHostToDevice, stream), "h2d_vlen");

        // 100% On-Device token embedding gather + sqrt(D) scaling!
        hipLaunchKernelGGL(k_tok_embed_gather_f32, dim3(T), dim3(256), 0, stream,
                           d_tok_embd_bf16, d_tok_ids, d_h, T, cfg.hidden_dim, vocab_size,
                           std::sqrt(float(cfg.hidden_dim)));

        return forward_on_device_batched(B, L, out768, out512, out256);
    }

    // 100% On-Device Vision Encoder -> keeps soft tokens on-device in d_vsoft [Ns, 512]!
    int forward_vision_on_device(const PreparedVisionInput& img) {
        if (!has_vision) throw std::runtime_error("Vision tower not loaded on MI50");
        hip_chk(hipSetDevice(dev_id), "hipSetDevice");
        const int px = img.patches_x;
        const int py = img.patches_y;
        const int Np = px * py;
        if (Np > kMaxVisPatches) throw std::runtime_error("Vision patches exceed max");
        if (img.chw_norm.size() > kMaxImgFloats) throw std::runtime_error("Vision image exceeds buffer");

        const int Dv = cfg.v_dim;
        const int Fv = cfg.v_ffn_dim;
        const int Hv = cfg.v_heads;

        hip_chk(hipMemcpyAsync(d_vimg, img.chw_norm.data(), img.chw_norm.size() * 4u, hipMemcpyHostToDevice, stream), "h2d_img");
        // 100% On-Device Vision Patch Conv2D + 2D Pos Embed (ZERO CPU math!)
        hipLaunchKernelGGL(k_vis_patch_conv2d_f32, dim3(Np, Dv / 64), dim3(64), 0, stream,
                           d_vimg, d_v_patch_embd, d_v_pos_embd, d_vh,
                           px, py, img.width, img.height, Dv, cfg.v_pos_size);

        for (int l = 0; l < cfg.v_layers; ++l) {
            const auto& V = v_layers[static_cast<size_t>(l)];
            hipLaunchKernelGGL(k_rms_norm_f32, dim3(Np), dim3(256), 0, stream,
                               d_vh, V.ln1, d_vnorm, Np, Dv, cfg.v_eps, 1.0f);
            sgemm_tn(d_vnorm, V.wq, d_vQ, Np, Dv, Dv);
            sgemm_tn(d_vnorm, V.wk, d_vK, Np, Dv, Dv);
            sgemm_tn(d_vnorm, V.wv, d_vV, Np, Dv, Dv);

            hipLaunchKernelGGL(k_vis_head_norm_rope_2d, dim3(Np, Hv), dim3(64), 0, stream,
                               d_vQ, V.q_norm, Np, px, Hv, cfg.v_eps, 1);
            hipLaunchKernelGGL(k_vis_head_norm_rope_2d, dim3(Np, Hv), dim3(64), 0, stream,
                               d_vK, V.k_norm, Np, px, Hv, cfg.v_eps, 1);
            hipLaunchKernelGGL(k_vis_head_norm_rope_2d, dim3(Np, Hv), dim3(64), 0, stream,
                               d_vV, nullptr, Np, px, Hv, cfg.v_eps, 0);

            if (Np <= 8192) {
                const float one = 1.0f, zero = 0.0f;
                for (int vh = 0; vh < Hv; ++vh) {
                    const float* q_ptr = d_vQ + size_t(vh) * 64u;
                    const float* k_ptr = d_vK + size_t(vh) * 64u;
                    const float* v_ptr = d_vV + size_t(vh) * 64u;
                    float* o_ptr = d_vctx + size_t(vh) * 64u;
                    blas_chk(rocblas_sgemm(blas, rocblas_operation_transpose, rocblas_operation_none,
                                           Np, Np, 64, &one, k_ptr, Dv, q_ptr, Dv, &zero, d_attn_S, Np),
                             "vis_qkt");
                    hipLaunchKernelGGL(k_vis_row_softmax_f32, dim3(Np), dim3(256), 0, stream, d_attn_S, Np);
                    blas_chk(rocblas_sgemm(blas, rocblas_operation_none, rocblas_operation_none,
                                           64, Np, Np, &one, v_ptr, Dv, d_attn_S, Np, &zero, o_ptr, Dv),
                             "vis_pv");
                }
            } else {
                hipLaunchKernelGGL(k_vis_flash_attn_f32, dim3(Np, Hv), dim3(64), 0, stream,
                                   d_vQ, d_vK, d_vV, d_vctx, Np, Hv);
            }

            sgemm_tn(d_vctx, V.wo, d_vout, Np, Dv, Dv);
            hipLaunchKernelGGL(k_post_norm_res_scale, dim3(Np), dim3(256), 0, stream,
                               d_vh, d_vout, V.attn_post_norm, Np, Dv, cfg.v_eps, 1.0f);

            hipLaunchKernelGGL(k_rms_norm_f32, dim3(Np), dim3(256), 0, stream,
                               d_vh, V.ln2, d_vnorm, Np, Dv, cfg.v_eps, 1.0f);
            sgemm_tn(d_vnorm, V.ffn_gate, d_vgate, Np, Dv, Fv);
            sgemm_tn(d_vnorm, V.ffn_up, d_vup, Np, Dv, Fv);
            const size_t n_ff = size_t(Np) * size_t(Fv);
            hipLaunchKernelGGL(k_geglu_inplace, dim3(static_cast<unsigned>((n_ff + 255) / 256)), dim3(256), 0, stream,
                               d_vgate, d_vup, n_ff);
            sgemm_tn(d_vgate, V.ffn_down, d_vout, Np, Fv, Dv);
            hipLaunchKernelGGL(k_post_norm_res_scale, dim3(Np), dim3(256), 0, stream,
                               d_vh, d_vout, V.ffn_post_norm, Np, Dv, cfg.v_eps, 1.0f);
        }

        const int ox = px / 3, oy = py / 3;
        const int Ns = ox * oy;
        hipLaunchKernelGGL(k_vis_pool3x3_rmsnorm, dim3(Ns), dim3(256), 0, stream,
                           d_vh, d_vpool, px, ox, oy, Dv, cfg.v_eps);
        sgemm_tn(d_vpool, d_mm_input_proj, d_vsoft, Ns, Dv, cfg.hidden_dim);
        return Ns;
    }

    std::vector<float> forward_vision(const PreparedVisionInput& img) {
        const int Ns = forward_vision_on_device(img);
        std::vector<float> out(size_t(Ns) * size_t(cfg.hidden_dim));
        hip_chk(hipMemcpyAsync(out.data(), d_vsoft, out.size() * 4u, hipMemcpyDeviceToHost, stream), "d2h_vsoft");
        hip_chk(hipStreamSynchronize(stream), "sync_vsoft");
        return out;
    }
};

HipGfx906Encoder::HipGfx906Encoder() : impl_(std::make_unique<Impl>()) {}
HipGfx906Encoder::~HipGfx906Encoder() = default;

void HipGfx906Encoder::load(int device_id,
                           const std::string& text_gguf_path,
                           const std::string& mmproj_gguf_path,
                           int max_batch_tokens) {
    impl_->owned_text_gguf.open(text_gguf_path, true);
    impl_->owned_tok.load_from_gguf(impl_->owned_text_gguf);
    const GgufFile* mm = nullptr;
    if (!mmproj_gguf_path.empty()) {
        impl_->owned_mm_gguf.open(mmproj_gguf_path, false);
        mm = &impl_->owned_mm_gguf;
    }
    impl_->init_on_device(device_id, impl_->owned_text_gguf, mm, &impl_->owned_tok, max_batch_tokens);
}

void HipGfx906Encoder::load_shared(int device_id,
                                  const GgufFile& text_gguf,
                                  const GgufFile* mm_gguf,
                                  const EgTokenizer* tok,
                                  int max_batch_tokens) {
    impl_->init_on_device(device_id, text_gguf, mm_gguf, tok, max_batch_tokens);
}

int HipGfx906Encoder::encode_spans_batch(const TokenSpan* spans, int B,
                                         float* out_768, float* out_512, float* out_256) {
    return impl_->encode_spans(spans, B, out_768, out_512, out_256);
}

std::vector<EmbeddingOutput> HipGfx906Encoder::encode_tokens_batch(
    const std::vector<std::vector<int32_t>>& batch_tokens) {
    const int B = static_cast<int>(batch_tokens.size());
    std::vector<TokenSpan> spans(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        spans[static_cast<size_t>(b)] = {batch_tokens[static_cast<size_t>(b)].data(),
                                         static_cast<int32_t>(batch_tokens[static_cast<size_t>(b)].size())};
    }
    std::vector<float> e768(size_t(B) * 768u), e512(size_t(B) * 512u), e256(size_t(B) * 256u);
    int tot_nan = encode_spans_batch(spans.data(), B, e768.data(), e512.data(), e256.data());
    std::vector<EmbeddingOutput> out(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        auto& o = out[static_cast<size_t>(b)];
        o.emb768.assign(e768.begin() + b * 768, e768.begin() + (b + 1) * 768);
        o.emb512.assign(e512.begin() + b * 512, e512.begin() + (b + 1) * 512);
        o.emb256.assign(e256.begin() + b * 256, e256.begin() + (b + 1) * 256);
        o.seq_len = static_cast<int>(batch_tokens[static_cast<size_t>(b)].size());
        o.nan_inf_count = (B == 1) ? tot_nan : impl_->hp_nan_counts[b];
    }
    return out;
}

EmbeddingOutput HipGfx906Encoder::encode_text(const std::string& text, int max_seq_len) {
    auto tokens = impl_->tok->encode(text, true, true, max_seq_len);
    return encode_tokens_batch({tokens})[0];
}

std::vector<float> HipGfx906Encoder::encode_vision_tokens(const PreparedVisionInput& img) {
    return impl_->forward_vision(img);
}

void HipGfx906Encoder::set_vision_quant_bits(const GgufFile& mm_gguf, int qbits) {
    if (!impl_->has_vision) throw std::runtime_error("Vision tower not loaded on MI50");
    hip_chk(hipSetDevice(impl_->dev_id), "hipSetDevice");
    auto overwrite = [&](float* dst, const GgufTensor& gt, int rows, int cols) {
        auto wf = gt.to_f32();
        if (qbits == 4) wf = dequantize_wht128_hlut4(quantize_wht128_hlut4(wf.data(), rows, cols));
        else if (qbits == 6) wf = quantize_dequant_wht128_hlut6(wf.data(), rows, cols).first;
        else if (qbits == 8) wf = dequantize_wht128_q8(quantize_wht128_q8(wf.data(), rows, cols));
        hip_chk(hipMemcpy(dst, wf.data(), wf.size() * sizeof(float), hipMemcpyHostToDevice), "reload_vis_q");
    };
    const int Dv = impl_->cfg.v_dim;
    const int Fv = impl_->cfg.v_ffn_dim;
    overwrite(impl_->d_mm_input_proj, mm_gguf.at("mm.input_projection.weight"), 512, Dv);
    for (int l = 0; l < impl_->cfg.v_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        auto& V = impl_->v_layers[static_cast<size_t>(l)];
        overwrite(V.wq, mm_gguf.at(p + "attn_q.weight"), Dv, Dv);
        overwrite(V.wk, mm_gguf.at(p + "attn_k.weight"), Dv, Dv);
        overwrite(V.wv, mm_gguf.at(p + "attn_v.weight"), Dv, Dv);
        overwrite(V.wo, mm_gguf.at(p + "attn_out.weight"), Dv, Dv);
        overwrite(V.ffn_gate, mm_gguf.at(p + "ffn_gate.weight"), Fv, Dv);
        overwrite(V.ffn_up, mm_gguf.at(p + "ffn_up.weight"), Fv, Dv);
        overwrite(V.ffn_down, mm_gguf.at(p + "ffn_down.weight"), Dv, Fv);
    }
    hip_chk(hipStreamSynchronize(impl_->stream), "reload_vis_sync");
}

EmbeddingOutput HipGfx906Encoder::encode_multimodal(const std::string& text,
                                                    const std::vector<PreparedVisionInput>& images,
                                                    int max_seq_len) {
    if (images.empty()) return encode_text(text, max_seq_len);
    hip_chk(hipSetDevice(impl_->dev_id), "hipSetDevice");

    const int D = impl_->cfg.hidden_dim;
    const float emb_scale = std::sqrt(float(D));
    std::vector<int32_t> bos = {EgTokenizer::kBosId};
    std::vector<int32_t> eos = {EgTokenizer::kEosId};
    std::vector<int32_t> img_beg = {EgTokenizer::kImageBegId};
    std::vector<int32_t> img_end = {EgTokenizer::kImageEndId};
    std::vector<int32_t> body = text.empty() ? std::vector<int32_t>{}
                                             : impl_->tok->encode(text, false, false, max_seq_len);

    // Assemble d_h 100% ON-DEVICE (ZERO host embedding math!)
    int pos = 0;
    auto push_toks_dev = [&](const std::vector<int32_t>& ids) {
        if (ids.empty() || pos >= max_seq_len) return;
        const int n = std::min(static_cast<int>(ids.size()), max_seq_len - pos);
        hip_chk(hipMemcpyAsync(impl_->d_tok_ids, ids.data(), size_t(n) * 4u, hipMemcpyHostToDevice, impl_->stream), "mm_tok");
        hipLaunchKernelGGL(k_tok_embed_gather_f32, dim3(n), dim3(256), 0, impl_->stream,
                           impl_->d_tok_embd_bf16, impl_->d_tok_ids, impl_->d_h + size_t(pos) * size_t(D),
                           n, D, impl_->vocab_size, emb_scale);
        pos += n;
    };

    push_toks_dev(bos);
    int total_vis = 0;
    for (const auto& img : images) {
        push_toks_dev(img_beg);
        const int Ns = impl_->forward_vision_on_device(img);
        const int take = std::min(Ns, max_seq_len - pos);
        if (take > 0) {
            const size_t tot = size_t(take) * size_t(D);
            hipLaunchKernelGGL(k_copy_f32_rows, dim3(static_cast<unsigned>((tot + 255) / 256)), dim3(256), 0, impl_->stream,
                               impl_->d_vsoft, impl_->d_h + size_t(pos) * size_t(D), take, D);
            pos += take;
            total_vis += take;
        }
        push_toks_dev(img_end);
    }
    push_toks_dev(body);
    push_toks_dev(eos);

    impl_->hp_valid_lens[0] = pos;
    hip_chk(hipMemcpyAsync(impl_->d_valid_lens, impl_->hp_valid_lens, 4u, hipMemcpyHostToDevice, impl_->stream), "mm_vlen");

    EmbeddingOutput out;
    out.emb768.resize(768);
    out.emb512.resize(512);
    out.emb256.resize(256);
    out.nan_inf_count = impl_->forward_on_device_batched(1, pos, out.emb768.data(), out.emb512.data(), out.emb256.data());
    out.seq_len = pos;
    out.vision_soft_tokens = total_vis;
    return out;
}

int HipGfx906Encoder::device_id() const noexcept { return impl_->dev_id; }
const EgTokenizer& HipGfx906Encoder::tokenizer() const { return *impl_->tok; }

// ============================================================================
// MultiMi50Pool (5x AMD Instinct MI50 100% On-Device Batched Pool)
// ============================================================================

void MultiMi50Pool::init(const std::vector<int>& device_ids,
                         const std::string& text_gguf_path,
                         const std::string& mmproj_gguf_path,
                         int max_batch_tokens) {
    text_gguf_.open(text_gguf_path, true);
    tok_.load_from_gguf(text_gguf_);
    has_mm_ = !mmproj_gguf_path.empty();
    if (has_mm_) mm_gguf_.open(mmproj_gguf_path, false);

    workers_.resize(device_ids.size());
    std::vector<std::thread> ths;
    std::exception_ptr eptr;
    std::mutex emtx;
    for (size_t i = 0; i < device_ids.size(); ++i) {
        ths.emplace_back([&, i]() {
            try {
                auto w = std::make_unique<HipGfx906Encoder>();
                w->load_shared(device_ids[i], text_gguf_, has_mm_ ? &mm_gguf_ : nullptr, &tok_, max_batch_tokens);
                workers_[i] = std::move(w);
            } catch (...) {
                std::lock_guard<std::mutex> lk(emtx);
                if (!eptr) eptr = std::current_exception();
            }
        });
    }
    for (auto& t : ths) t.join();
    if (eptr) std::rethrow_exception(eptr);
}

void MultiMi50Pool::encode_texts_parallel(const std::vector<std::string>& texts,
                                          int max_seq_len,
                                          std::vector<float>& out_768,
                                          std::vector<float>& out_512,
                                          std::vector<float>& out_256,
                                          int* total_nan_inf) {
    const size_t N = texts.size();
    out_768.resize(N * 768u);
    out_512.resize(N * 512u);
    out_256.resize(N * 256u);
    if (N == 0) return;

    // Lock-free BPE tokenization on EPYC (zero neural math!)
    std::vector<std::vector<int32_t>> all_toks(N);
    {
        const size_t n_threads = std::min<size_t>(26u, std::max<size_t>(1u, std::thread::hardware_concurrency()));
        std::atomic<size_t> tok_cursor{0};
        std::vector<std::thread> t_workers;
        for (size_t tw = 0; tw < n_threads; ++tw) {
            t_workers.emplace_back([&]() {
                while (true) {
                    const size_t beg = tok_cursor.fetch_add(256u);
                    if (beg >= N) break;
                    const size_t end = std::min(N, beg + 256u);
                    for (size_t i = beg; i < end; ++i)
                        all_toks[i] = tok_.encode(texts[i], true, true, max_seq_len);
                }
            });
        }
        for (auto& th : t_workers) th.join();
    }

    // Sort by length so every B=32..64 micro-batch has minimal pad waste (<2%)!
    std::vector<size_t> order(N);
    for (size_t i = 0; i < N; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return all_toks[a].size() > all_toks[b].size(); });

    std::vector<std::vector<size_t>> batches;
    constexpr size_t kMaxBatchToks = 32768;
    constexpr size_t kMaxB = 64;
    for (size_t i = 0; i < N; ) {
        const size_t lmax = std::max<size_t>(1u, all_toks[order[i]].size());
        const size_t take = std::max<size_t>(1u, std::min<size_t>(kMaxB, std::min<size_t>(N - i, kMaxBatchToks / lmax)));
        std::vector<size_t> mb;
        mb.reserve(take);
        for (size_t k = 0; k < take; ++k) mb.push_back(order[i + k]);
        batches.push_back(std::move(mb));
        i += take;
    }

    std::atomic<size_t> next_b{0};
    std::atomic<int> nan_acc{0};
    std::exception_ptr eptr;
    std::mutex emtx;

    std::vector<std::thread> ths;
    for (size_t w = 0; w < workers_.size(); ++w) {
        ths.emplace_back([&, w]() {
            try {
                std::vector<TokenSpan> spans;
                std::vector<float> b768, b512, b256;
                while (true) {
                    const size_t bi = next_b.fetch_add(1);
                    if (bi >= batches.size()) break;
                    const auto& mb = batches[bi];
                    const int B = static_cast<int>(mb.size());
                    spans.resize(static_cast<size_t>(B));
                    for (int k = 0; k < B; ++k) {
                        const auto& tk = all_toks[mb[static_cast<size_t>(k)]];
                        spans[static_cast<size_t>(k)] = {tk.data(), static_cast<int32_t>(tk.size())};
                    }
                    b768.resize(size_t(B) * 768u);
                    b512.resize(size_t(B) * 512u);
                    b256.resize(size_t(B) * 256u);
                    int ln = workers_[w]->encode_spans_batch(spans.data(), B, b768.data(), b512.data(), b256.data());
                    nan_acc.fetch_add(ln);
                    for (int k = 0; k < B; ++k) {
                        const size_t idx = mb[static_cast<size_t>(k)];
                        std::memcpy(out_768.data() + idx * 768u, b768.data() + size_t(k) * 768u, 768u * 4u);
                        std::memcpy(out_512.data() + idx * 512u, b512.data() + size_t(k) * 512u, 512u * 4u);
                        std::memcpy(out_256.data() + idx * 256u, b256.data() + size_t(k) * 256u, 256u * 4u);
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(emtx);
                if (!eptr) eptr = std::current_exception();
            }
        });
    }
    for (auto& t : ths) t.join();
    if (eptr) std::rethrow_exception(eptr);
    if (total_nan_inf) *total_nan_inf = nan_acc.load();
}

EmbeddingOutput MultiMi50Pool::encode_text(const std::string& text, int max_seq_len) {
    return workers_.at(0)->encode_text(text, max_seq_len);
}

EmbeddingOutput MultiMi50Pool::encode_multimodal(const std::string& text,
                                                 const std::vector<PreparedVisionInput>& images,
                                                 int max_seq_len) {
    return workers_.at(0)->encode_multimodal(text, images, max_seq_len);
}

} // namespace eg
