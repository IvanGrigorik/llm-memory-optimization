// Paged-KV decode attention: one block per (sequence, kv head).
// 8 warps split the token range; each warp keeps the online-softmax state of the whole
// GQA group, so every K/V byte is read from DRAM exactly once. Per-warp partials are
// merged through shared memory at the end. q, K, V are loaded 8 B per lane (half4).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;           // tokens per KV page
constexpr int PA_HEAD_DIM = 128;           // head dimension
constexpr int PA_WARPS = 8;                // warps per block, also the token interleave factor
constexpr int PA_MAX_G = 4;                // q heads per kv head held in registers
constexpr int PA_DIMS = PA_HEAD_DIM / 32;  // 4 halves per lane
constexpr float PA_NEG_INF = -1.0e30f;     // sentinel instead of -inf (no NaN paths)

struct __align__(8) PA_H4 { __half2 a; __half2 b; };

__device__ __forceinline__ float pa_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                                       int num_kv_heads, int max_pages_per_seq, float scale) {
    __shared__ float red[PA_WARPS][PA_HEAD_DIM + 2];
    const int b = blockIdx.y;
    const int kvh = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int G = num_q_heads / num_kv_heads;
    const int len = seq_lens[b];
    const int bt = b * max_pages_per_seq;
    const int h0 = kvh * G;
    const int dbase = lane * PA_DIMS;

    if (len <= 0) {
        for (int i = tid; i < G * PA_HEAD_DIM; i += blockDim.x)
            out[(static_cast<std::size_t>(b) * num_q_heads + h0) * PA_HEAD_DIM + i] = 0.f;
        return;
    }

    for (int g0 = 0; g0 < G; g0 += PA_MAX_G) {
        const int gn = min(PA_MAX_G, G - g0);
        float qv[PA_MAX_G][PA_DIMS];
        float acc[PA_MAX_G][PA_DIMS];
        float m[PA_MAX_G], l[PA_MAX_G];
#pragma unroll
        for (int i = 0; i < PA_MAX_G; ++i) {
            const int hh = h0 + g0 + (i < gn ? i : 0);
            const PA_H4 qq = *reinterpret_cast<const PA_H4*>(
                q + (static_cast<std::size_t>(b) * num_q_heads + hh) * PA_HEAD_DIM + dbase);
            const float2 f0 = __half22float2(qq.a), f1 = __half22float2(qq.b);
            qv[i][0] = f0.x; qv[i][1] = f0.y; qv[i][2] = f1.x; qv[i][3] = f1.y;
            m[i] = PA_NEG_INF;
            l[i] = 0.f;
#pragma unroll
            for (int d = 0; d < PA_DIMS; ++d) acc[i][d] = 0.f;
        }

        int t = warp;
        while (t < len) {
            const int t2 = t + PA_WARPS;
            const bool has2 = t2 < len;
            const int tt2 = has2 ? t2 : t;
            const int pg1 = block_table[bt + (t >> 4)];
            const int pg2 = has2 ? block_table[bt + (tt2 >> 4)] : pg1;
            const std::size_t o1 =
                ((static_cast<std::size_t>(pg1 * PA_PAGE_SIZE + (t & 15)) * num_kv_heads) + kvh) * PA_HEAD_DIM + dbase;
            const std::size_t o2 =
                ((static_cast<std::size_t>(pg2 * PA_PAGE_SIZE + (tt2 & 15)) * num_kv_heads) + kvh) * PA_HEAD_DIM + dbase;
            const PA_H4 k1 = *reinterpret_cast<const PA_H4*>(k_cache + o1);
            const PA_H4 k2 = *reinterpret_cast<const PA_H4*>(k_cache + o2);
            const PA_H4 v1 = *reinterpret_cast<const PA_H4*>(v_cache + o1);
            const PA_H4 v2 = *reinterpret_cast<const PA_H4*>(v_cache + o2);
            float kf1[PA_DIMS], kf2[PA_DIMS], vf1[PA_DIMS], vf2[PA_DIMS];
            { const float2 a = __half22float2(k1.a), c = __half22float2(k1.b); kf1[0]=a.x; kf1[1]=a.y; kf1[2]=c.x; kf1[3]=c.y; }
            { const float2 a = __half22float2(k2.a), c = __half22float2(k2.b); kf2[0]=a.x; kf2[1]=a.y; kf2[2]=c.x; kf2[3]=c.y; }
            { const float2 a = __half22float2(v1.a), c = __half22float2(v1.b); vf1[0]=a.x; vf1[1]=a.y; vf1[2]=c.x; vf1[3]=c.y; }
            { const float2 a = __half22float2(v2.a), c = __half22float2(v2.b); vf2[0]=a.x; vf2[1]=a.y; vf2[2]=c.x; vf2[3]=c.y; }
#pragma unroll
            for (int i = 0; i < PA_MAX_G; ++i) {
                if (i < gn) {
                    float d1 = qv[i][0]*kf1[0] + qv[i][1]*kf1[1] + qv[i][2]*kf1[2] + qv[i][3]*kf1[3];
                    float d2 = qv[i][0]*kf2[0] + qv[i][1]*kf2[1] + qv[i][2]*kf2[2] + qv[i][3]*kf2[3];
                    d1 = pa_warp_sum(d1) * scale;
                    d2 = has2 ? pa_warp_sum(d2) * scale : PA_NEG_INF;
                    const float mn1 = fmaxf(m[i], d1);
                    const float c1 = expf(m[i] - mn1);
                    const float p1 = expf(d1 - mn1);
                    m[i] = mn1;
                    l[i] = l[i] * c1 + p1;
#pragma unroll
                    for (int d = 0; d < PA_DIMS; ++d) acc[i][d] = acc[i][d] * c1 + p1 * vf1[d];
                    const float mn2 = fmaxf(m[i], d2);
                    const float c2 = expf(m[i] - mn2);
                    const float p2 = expf(d2 - mn2);
                    m[i] = mn2;
                    l[i] = l[i] * c2 + p2;
#pragma unroll
                    for (int d = 0; d < PA_DIMS; ++d) acc[i][d] = acc[i][d] * c2 + p2 * vf2[d];
                }
            }
            t += 2 * PA_WARPS;
        }

        // merge this block's PA_WARPS partials for every q head of the group
        for (int i = 0; i < gn; ++i) {
            if (lane == 0) { red[warp][PA_HEAD_DIM] = m[i]; red[warp][PA_HEAD_DIM + 1] = l[i]; }
#pragma unroll
            for (int d = 0; d < PA_DIMS; ++d) red[warp][dbase + d] = acc[i][d];
            __syncthreads();
            if (tid < PA_HEAD_DIM) {
                float mx = PA_NEG_INF;
#pragma unroll
                for (int w = 0; w < PA_WARPS; ++w) mx = fmaxf(mx, red[w][PA_HEAD_DIM]);
                float sum = 0.f, a = 0.f;
#pragma unroll
                for (int w = 0; w < PA_WARPS; ++w) {
                    const float c = expf(red[w][PA_HEAD_DIM] - mx);
                    sum += red[w][PA_HEAD_DIM + 1] * c;
                    a += red[w][tid] * c;
                }
                out[(static_cast<std::size_t>(b) * num_q_heads + h0 + g0 + i) * PA_HEAD_DIM + tid] = a / sum;
            }
            __syncthreads();
        }
    }
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const dim3 grid(num_kv_heads, batch);
    paged_attention_kernel<<<grid, 32 * PA_WARPS, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                              num_q_heads, num_kv_heads, max_pages_per_seq, scale);
}
