// Split-KV paged decode attention with the chunk merge fused into the main kernel.
// Block = (kv head, 4-q-head group, sequence, 2048-token chunk); 8 tokens per group in flight; last block merges.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;
constexpr int PA_HEAD_DIM = 128;
constexpr int PA_CHUNK = 2048;
constexpr int PA_PAGES_PER_CHUNK = PA_CHUNK / PA_PAGE_SIZE;
constexpr int PA_THREADS = 128;
constexpr int PA_GROUPS = 8;
constexpr int PA_HPB = 4;
constexpr int PA_U = 8;
constexpr int PA_WS_STRIDE = 132;

__device__ __forceinline__ void pa_unpack8(const uint4& r, float* f) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 t = __half22float2(h2[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

__global__ __launch_bounds__(PA_THREADS, 3) void paged_attention_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int* __restrict__ block_table, const int* __restrict__ seq_lens, float* __restrict__ ws,
    unsigned int* __restrict__ counters, float* __restrict__ out, int num_q_heads, int num_kv_heads,
    int max_pages_per_seq, int nchunks, float scale) {
    const int G = num_q_heads / num_kv_heads;
    const int QB = (G + PA_HPB - 1) / PA_HPB;
    const int kv = blockIdx.x / QB, qb = blockIdx.x % QB, b = blockIdx.y, c = blockIdx.z;
    const int len = seq_lens[b];
    const int chunk_start = c * PA_CHUNK;
    if (chunk_start >= len) return;  // block-uniform
    const int chunk_end = min(len, chunk_start + PA_CHUNK);
    const int n = chunk_end - chunk_start;
    const int tid = threadIdx.x, g = tid >> 4, j = tid & 15;

    __shared__ int sm_pg[PA_PAGES_PER_CHUNK];
    __shared__ float sm_m[PA_GROUPS][PA_HPB];
    __shared__ float sm_l[PA_GROUPS][PA_HPB];
    __shared__ __align__(16) float sm_acc[PA_GROUPS][PA_HPB][PA_HEAD_DIM];
    __shared__ int s_last;

    const int* bt = block_table + (size_t)b * max_pages_per_seq;
    const int npg = (n + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    const int pg0 = chunk_start / PA_PAGE_SIZE;
    for (int i = tid; i < npg; i += PA_THREADS) sm_pg[i] = bt[pg0 + i];

    float qf[PA_HPB][8];
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        const int hi = qb * PA_HPB + hh;
        if (hi < G) {
            const int qh = kv * G + hi;
            uint4 raw = *reinterpret_cast<const uint4*>(q + ((size_t)b * num_q_heads + qh) * PA_HEAD_DIM + 8 * j);
            pa_unpack8(raw, qf[hh]);
#pragma unroll
            for (int k = 0; k < 8; ++k) qf[hh][k] *= scale;
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) qf[hh][k] = 0.f;
        }
    }

    float m[PA_HPB], l[PA_HPB], acc[PA_HPB][8];
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        m[hh] = -1e30f;
        l[hh] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[hh][k] = 0.f;
    }

    __syncthreads();  // sm_pg ready

    for (int it = 0; it < n; it += PA_GROUPS * PA_U) {
        uint4 kr[PA_U], vr[PA_U];
        bool val[PA_U];
#pragma unroll
        for (int u = 0; u < PA_U; ++u) {
            const int r = it + u * PA_GROUPS + g;
            val[u] = r < n;
            const int rc = val[u] ? r : n - 1;
            const int page = sm_pg[rc / PA_PAGE_SIZE];
            const size_t off =
                ((size_t)(page * PA_PAGE_SIZE + (rc % PA_PAGE_SIZE)) * num_kv_heads + kv) * PA_HEAD_DIM + 8 * j;
            kr[u] = *reinterpret_cast<const uint4*>(k_cache + off);
            vr[u] = *reinterpret_cast<const uint4*>(v_cache + off);
        }

        float s[PA_U][PA_HPB];
#pragma unroll
        for (int u = 0; u < PA_U; ++u) {
            float kf[8];
            pa_unpack8(kr[u], kf);
#pragma unroll
            for (int hh = 0; hh < PA_HPB; ++hh) {
                float d = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) d = fmaf(qf[hh][k], kf[k], d);
                s[u][hh] = d;
            }
        }
#pragma unroll
        for (int u = 0; u < PA_U; ++u)
#pragma unroll
            for (int hh = 0; hh < PA_HPB; ++hh) {
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) s[u][hh] += __shfl_xor_sync(0xffffffffu, s[u][hh], o);
                if (!val[u]) s[u][hh] = -INFINITY;
            }

#pragma unroll
        for (int u = 0; u < PA_U; ++u) {
            float vf[8];
            pa_unpack8(vr[u], vf);
#pragma unroll
            for (int hh = 0; hh < PA_HPB; ++hh) {
                const float sv = s[u][hh];
                const float mn = fmaxf(m[hh], sv);
                const float corr = __expf(m[hh] - mn);
                const float p = __expf(sv - mn);
                l[hh] = l[hh] * corr + p;
                m[hh] = mn;
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[hh][k] = fmaf(acc[hh][k], corr, p * vf[k]);
            }
        }
    }

    // combine the 8 groups of this block
    if (j == 0) {
#pragma unroll
        for (int hh = 0; hh < PA_HPB; ++hh) {
            sm_m[g][hh] = m[hh];
            sm_l[g][hh] = l[hh];
        }
    }
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        float4* dst = reinterpret_cast<float4*>(&sm_acc[g][hh][8 * j]);
        dst[0] = make_float4(acc[hh][0], acc[hh][1], acc[hh][2], acc[hh][3]);
        dst[1] = make_float4(acc[hh][4], acc[hh][5], acc[hh][6], acc[hh][7]);
    }
    __syncthreads();

    const int d = tid;
#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        if (qb * PA_HPB + hh < G) {
            float M = -1e30f;
#pragma unroll
            for (int gg = 0; gg < PA_GROUPS; ++gg) M = fmaxf(M, sm_m[gg][hh]);
            float A = 0.f, L = 0.f;
#pragma unroll
            for (int gg = 0; gg < PA_GROUPS; ++gg) {
                const float w = __expf(sm_m[gg][hh] - M);
                A = fmaf(w, sm_acc[gg][hh][d], A);
                L = fmaf(w, sm_l[gg][hh], L);
            }
            const int h = kv * G + qb * PA_HPB + hh;
            float* dst = ws + ((size_t)(b * num_q_heads + h) * nchunks + c) * PA_WS_STRIDE;
            dst[d] = A;
            if (d == 0) {
                dst[128] = M;
                dst[129] = L;
            }
        }
    }

    // last block of this (sequence, head group) to finish performs the merge
    __threadfence();
    __syncthreads();
    const int nch = (len + PA_CHUNK - 1) / PA_CHUNK;
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&counters[b * gridDim.x + blockIdx.x], 1u);
        s_last = (prev == (unsigned int)(nch - 1));
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

#pragma unroll
    for (int hh = 0; hh < PA_HPB; ++hh) {
        if (qb * PA_HPB + hh < G) {
            const int h = kv * G + qb * PA_HPB + hh;
            const float* base = ws + ((size_t)(b * num_q_heads + h) * nchunks) * PA_WS_STRIDE;
            float M = -1e30f;
            for (int cc = 0; cc < nch; ++cc) M = fmaxf(M, __ldcg(base + cc * PA_WS_STRIDE + 128));
            float A = 0.f, L = 0.f;
            for (int cc = 0; cc < nch; ++cc) {
                const float w = __expf(__ldcg(base + cc * PA_WS_STRIDE + 128) - M);
                A = fmaf(w, __ldcg(base + cc * PA_WS_STRIDE + d), A);
                L = fmaf(w, __ldcg(base + cc * PA_WS_STRIDE + 129), L);
            }
            out[((size_t)b * num_q_heads + h) * PA_HEAD_DIM + d] = (L > 0.f) ? A / L : 0.f;
        }
    }
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    static float* g_ws = nullptr;
    static size_t g_ws_cap = 0;
    static unsigned int* g_cnt = nullptr;
    static size_t g_cnt_cap = 0;
    const int G = num_q_heads / num_kv_heads;
    const int QB = (G + PA_HPB - 1) / PA_HPB;
    const int nchunks = (max_pages_per_seq * PA_PAGE_SIZE + PA_CHUNK - 1) / PA_CHUNK;
    const size_t need = (size_t)batch * num_q_heads * nchunks * PA_WS_STRIDE;
    const size_t cnt_need = (size_t)batch * QB * num_kv_heads;
    if (need > g_ws_cap) {
        if (g_ws) cudaFree(g_ws);
        cudaMalloc(&g_ws, need * sizeof(float));
        g_ws_cap = need;
    }
    if (cnt_need > g_cnt_cap) {
        if (g_cnt) cudaFree(g_cnt);
        cudaMalloc(&g_cnt, cnt_need * sizeof(unsigned int));
        g_cnt_cap = cnt_need;
    }
    cudaMemsetAsync(g_cnt, 0, cnt_need * sizeof(unsigned int), stream);
    const dim3 grid(QB * num_kv_heads, batch, nchunks);
    paged_attention_kernel<<<grid, PA_THREADS, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, g_ws, g_cnt,
                                                            out, num_q_heads, num_kv_heads, max_pages_per_seq,
                                                            nchunks, scale);
}
