// Split-K paged decode attention. Block = (token chunk, kv head group of up to 4 q heads, seq).
// K/V are read once per kv head (GQA reuse), 16 B vector loads, online softmax per token group,
// then a small combine kernel merges chunk partials. Chunk halved to 512 tokens for better tail balance.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

constexpr int PA_PAGE_SIZE = 16;   // tokens per KV page
constexpr int PA_HEAD_DIM = 128;   // head dim
constexpr int PA_THREADS = 128;    // 8 token groups x 16 threads, 8 dims per thread
constexpr int PA_HPB = 4;          // query heads per block sharing one K/V stream
constexpr int PA_UNROLL = 2;       // tokens per group in flight
constexpr int PA_MIN_CHUNK = 512;  // tokens per block (minimum)
constexpr int PA_MAX_CHUNKS = 64;
constexpr int PA_ROW_CAP = 131072; // partial rows = batch * q_heads * chunks
constexpr float PA_NEG = -1.0e30f;

__device__ float2 g_pa_ml[PA_ROW_CAP];
__device__ float g_pa_acc[PA_ROW_CAP * PA_HEAD_DIM];

__device__ __forceinline__ void pa_unpack8(const uint4& r, float* f) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 t = __half22float2(h2[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

__global__ void __launch_bounds__(PA_THREADS) paged_attention_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int* __restrict__ block_table, const int* __restrict__ seq_lens, int num_q_heads, int num_kv_heads,
    int max_pages_per_seq, float scale, int chunk, int nch_max) {
    const int c = blockIdx.x;
    const int G = num_q_heads / num_kv_heads;
    const int hgrp = (G + PA_HPB - 1) / PA_HPB;
    const int kv = blockIdx.y / hgrp;
    const int hg = blockIdx.y % hgrp;
    const int b = blockIdx.z;
    const int L = seq_lens[b];
    const int start = c * chunk;
    if (start >= L) return;
    const int end = min(start + chunk, L);
    const int ntok = end - start;
    const int tid = threadIdx.x, grp = tid >> 4, sub = tid & 15;

    __shared__ float sm_acc[8][PA_HPB][PA_HEAD_DIM];
    __shared__ float sm_m[8][PA_HPB];
    __shared__ float sm_l[8][PA_HPB];

    // Load q for this block's heads (pre-scaled), 8 dims per thread.
    float qf[PA_HPB][8];
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        const int lh = hg * PA_HPB + hh;
        if (lh < G) {
            const uint4 r = *reinterpret_cast<const uint4*>(
                q + ((size_t)b * num_q_heads + kv * G + lh) * PA_HEAD_DIM + sub * 8);
            pa_unpack8(r, qf[hh]);
#pragma unroll
            for (int i = 0; i < 8; ++i) qf[hh][i] *= scale;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) qf[hh][i] = 0.f;
        }
    }

    float m[PA_HPB], l[PA_HPB], acc[PA_HPB][8];
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        m[hh] = PA_NEG;
        l[hh] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[hh][i] = 0.f;
    }

    const int* bt = block_table + (size_t)b * max_pages_per_seq;
    const int niter = (ntok + 7) >> 3;
    for (int it = 0; it < niter; it += PA_UNROLL) {
        uint4 kr[PA_UNROLL], vr[PA_UNROLL];
        bool valid[PA_UNROLL];
#pragma unroll
        for (int u = 0; u < PA_UNROLL; ++u) {
            const int tl = (it + u) * 8 + grp;
            valid[u] = tl < ntok;
            kr[u] = make_uint4(0, 0, 0, 0);
            vr[u] = make_uint4(0, 0, 0, 0);
            if (valid[u]) {
                const int t = start + tl;
                const int page = bt[t >> 4];
                const size_t base =
                    (((size_t)page * PA_PAGE_SIZE + (t & 15)) * num_kv_heads + kv) * PA_HEAD_DIM + sub * 8;
                kr[u] = *reinterpret_cast<const uint4*>(k_cache + base);
                vr[u] = *reinterpret_cast<const uint4*>(v_cache + base);
            }
        }
#pragma unroll
        for (int u = 0; u < PA_UNROLL; ++u) {
            float kf[8], vf[8];
            pa_unpack8(kr[u], kf);
            pa_unpack8(vr[u], vf);
            float s[PA_HPB];
#pragma unroll
            for (int hh = 0; hh < PA_HPB; ++hh) {
                float d = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += qf[hh][i] * kf[i];
                s[hh] = d;
            }
            // Reduce across the 16 lanes of this token group (xor offsets stay within the half-warp).
#pragma unroll
            for (int hh = 0; hh < PA_HPB; ++hh) {
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) s[hh] += __shfl_xor_sync(0xffffffffu, s[hh], off);
            }
#pragma unroll
            for (int hh = 0; hh < PA_HPB; ++hh) {
                const float sc = valid[u] ? s[hh] : PA_NEG;
                const float mn = fmaxf(m[hh], sc);
                const float corr = expf(m[hh] - mn);
                const float p = valid[u] ? expf(sc - mn) : 0.f;
                l[hh] = l[hh] * corr + p;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[hh][i] = acc[hh][i] * corr + p * vf[i];
                m[hh] = mn;
            }
        }
    }

    // Merge the 8 token-group states of this block through shared memory.
    if (sub == 0) {
#pragma unroll
        for (int hh = 0; hh < PA_HPB; ++hh) {
            sm_m[grp][hh] = m[hh];
            sm_l[grp][hh] = l[hh];
        }
    }
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh)
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_acc[grp][hh][sub * 8 + i] = acc[hh][i];
    __syncthreads();

    const int d = tid;
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        const int lh = hg * PA_HPB + hh;
        if (lh >= G) continue;
        float M = PA_NEG;
#pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) M = fmaxf(M, sm_m[g2][hh]);
        float Ls = 0.f, A = 0.f;
#pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            const float w = expf(sm_m[g2][hh] - M);
            Ls += w * sm_l[g2][hh];
            A += w * sm_acc[g2][hh][d];
        }
        const size_t bh = (size_t)b * num_q_heads + kv * G + lh;
        const size_t row = bh * nch_max + c;
        g_pa_acc[row * PA_HEAD_DIM + d] = A;
        if (d == 0) g_pa_ml[row] = make_float2(M, Ls);
    }
}

// Merge chunk partials per (sequence, query head).
__global__ void pa_combine_kernel(const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                                  int nch_max, int chunk) {
    const int bh = blockIdx.x;
    const int b = bh / num_q_heads;
    const int d = threadIdx.x;
    const int nch = (seq_lens[b] + chunk - 1) / chunk;
    const float2* ml = g_pa_ml + (size_t)bh * nch_max;
    const float* A = g_pa_acc + (size_t)bh * nch_max * PA_HEAD_DIM + d;
    float M = PA_NEG;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, ml[c].x);
    float Ls = 0.f, O = 0.f;
    for (int c = 0; c < nch; ++c) {
        const float2 v = ml[c];
        const float w = expf(v.x - M);
        Ls += w * v.y;
        O += w * A[(size_t)c * PA_HEAD_DIM];
    }
    out[(size_t)bh * PA_HEAD_DIM + d] = O / Ls;
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const int max_tokens = max_pages_per_seq * PA_PAGE_SIZE;
    int chunk = (max_tokens + PA_MAX_CHUNKS - 1) / PA_MAX_CHUNKS;
    chunk = (chunk + 15) / 16 * 16;
    if (chunk < PA_MIN_CHUNK) chunk = PA_MIN_CHUNK;
    const int nch_max = (max_tokens + chunk - 1) / chunk;
    const int G = num_q_heads / num_kv_heads;
    const int hgrp = (G + PA_HPB - 1) / PA_HPB;
    const dim3 grid(nch_max, num_kv_heads * hgrp, batch);
    paged_attention_kernel<<<grid, PA_THREADS, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, num_q_heads,
                                                            num_kv_heads, max_pages_per_seq, scale, chunk, nch_max);
    pa_combine_kernel<<<batch * num_q_heads, PA_HEAD_DIM, 0, stream>>>(seq_lens, out, num_q_heads, nch_max, chunk);
}
