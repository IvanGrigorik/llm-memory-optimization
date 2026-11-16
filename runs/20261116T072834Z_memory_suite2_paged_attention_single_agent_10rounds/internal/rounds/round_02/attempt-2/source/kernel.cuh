// Paged-KV decode attention, split-K over tokens.
// Kernel A (paged_attention_kernel): one block per (sequence, token chunk); the 8 warps own the
// 8 kv heads, so the block reads a full 2048 B token row (K and V) contiguously, and each warp
// keeps the online-softmax state of its GQA group in registers. Per-chunk partials go to a
// static scratch buffer; a small merge kernel combines the chunks.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;                  // tokens per KV page
constexpr int PA_HEAD_DIM = 128;                  // head dimension
constexpr int PA_WARPS = 8;                       // warps per block = kv heads read in lockstep
constexpr int PA_MAX_G = 4;                       // q heads per kv head held in registers
constexpr int PA_DIMS = PA_HEAD_DIM / 32;         // 4 halves per lane
constexpr int PA_PART_STRIDE = PA_HEAD_DIM + 4;   // 132 floats, keeps float4 stores aligned
constexpr int PA_CHUNK_TOKENS = 1024;             // target tokens per block
constexpr int PA_MAX_CHUNKS = 64;
constexpr int PA_PART_CAP = 5 * 1024 * 1024;      // scratch floats (20 MB)
constexpr float PA_NEG_INF = -1.0e30f;

union PA_H4 { uint2 u; __half2 h[2]; };

__device__ __align__(16) float g_partials[PA_PART_CAP];

__device__ __forceinline__ float pa_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                                       const int* __restrict__ seq_lens, float* __restrict__ partials,
                                       int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                       int num_chunks) {
    const int b = blockIdx.y, ci = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int len = seq_lens[b];
    const int chunk = (len + num_chunks - 1) / num_chunks;
    const int t0 = ci * chunk;
    const int t1 = min(len, t0 + chunk);
    if (t1 <= t0) return;                       // empty chunk; the merge kernel skips it too
    const int G = num_q_heads / num_kv_heads;
    const int bt = b * max_pages_per_seq;
    const int dbase = lane * PA_DIMS;
    const int pgbase = (b * num_chunks + ci) * num_q_heads;

    for (int kvh = warp; kvh < num_kv_heads; kvh += PA_WARPS) {
        const int h0 = kvh * G;
        for (int g0 = 0; g0 < G; g0 += PA_MAX_G) {
            const int gn = min(PA_MAX_G, G - g0);
            float qv[PA_MAX_G][PA_DIMS];
            float acc[PA_MAX_G][PA_DIMS];
            float m[PA_MAX_G], l[PA_MAX_G];
#pragma unroll
            for (int i = 0; i < PA_MAX_G; ++i) {
                const int hh = h0 + g0 + (i < gn ? i : 0);
                PA_H4 qq;
                qq.u = *reinterpret_cast<const uint2*>(
                    q + (static_cast<std::size_t>(b) * num_q_heads + hh) * PA_HEAD_DIM + dbase);
                const float2 f0 = __half22float2(qq.h[0]), f1 = __half22float2(qq.h[1]);
                qv[i][0] = f0.x; qv[i][1] = f0.y; qv[i][2] = f1.x; qv[i][3] = f1.y;
                m[i] = PA_NEG_INF;
                l[i] = 0.f;
#pragma unroll
                for (int d = 0; d < PA_DIMS; ++d) acc[i][d] = 0.f;
            }

            for (int t = t0; t < t1; t += 2) {
                const bool has2 = (t + 1) < t1;
                const int pg1 = block_table[bt + (t >> 4)];
                const int pg2 = ((t & 15) == 15 && has2) ? block_table[bt + ((t >> 4) + 1)] : pg1;
                const std::size_t o1 =
                    ((static_cast<std::size_t>(pg1 * PA_PAGE_SIZE + (t & 15)) * num_kv_heads) + kvh) * PA_HEAD_DIM + dbase;
                const std::size_t o2 =
                    ((static_cast<std::size_t>(pg2 * PA_PAGE_SIZE + ((t + 1) & 15)) * num_kv_heads) + kvh) * PA_HEAD_DIM + dbase;
                PA_H4 k1, k2, v1, v2;
                k1.u = *reinterpret_cast<const uint2*>(k_cache + o1);
                k2.u = *reinterpret_cast<const uint2*>(k_cache + (has2 ? o2 : o1));
                v1.u = *reinterpret_cast<const uint2*>(v_cache + o1);
                v2.u = *reinterpret_cast<const uint2*>(v_cache + (has2 ? o2 : o1));
                float kf1[PA_DIMS], kf2[PA_DIMS], vf1[PA_DIMS], vf2[PA_DIMS];
                { const float2 a = __half22float2(k1.h[0]), c = __half22float2(k1.h[1]); kf1[0]=a.x; kf1[1]=a.y; kf1[2]=c.x; kf1[3]=c.y; }
                { const float2 a = __half22float2(k2.h[0]), c = __half22float2(k2.h[1]); kf2[0]=a.x; kf2[1]=a.y; kf2[2]=c.x; kf2[3]=c.y; }
                { const float2 a = __half22float2(v1.h[0]), c = __half22float2(v1.h[1]); vf1[0]=a.x; vf1[1]=a.y; vf1[2]=c.x; vf1[3]=c.y; }
                { const float2 a = __half22float2(v2.h[0]), c = __half22float2(v2.h[1]); vf2[0]=a.x; vf2[1]=a.y; vf2[2]=c.x; vf2[3]=c.y; }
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
            }

            for (int i = 0; i < gn; ++i) {
                float* pp = partials + static_cast<std::size_t>(pgbase + h0 + g0 + i) * PA_PART_STRIDE;
                *reinterpret_cast<float4*>(pp + dbase) =
                    make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                if (lane == 0) { pp[PA_HEAD_DIM] = m[i]; pp[PA_HEAD_DIM + 1] = l[i]; }
            }
        }
    }
}

// Merge the per-chunk online-softmax partials of one (sequence, q head).
__global__ void pa_merge_kernel(const float* __restrict__ partials, const int* __restrict__ seq_lens,
                                float* __restrict__ out, int num_q_heads, int num_chunks) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int len = seq_lens[b];
    int nc = 0;
    if (len > 0) {
        const int chunk = (len + num_chunks - 1) / num_chunks;
        nc = min(num_chunks, (len + chunk - 1) / chunk);
    }
    const std::size_t stride = static_cast<std::size_t>(num_q_heads) * PA_PART_STRIDE;
    const float* base = partials + static_cast<std::size_t>(b * num_chunks) * stride + h * PA_PART_STRIDE;
    float mx = PA_NEG_INF;
    for (int c = 0; c < nc; ++c) mx = fmaxf(mx, base[c * stride + PA_HEAD_DIM]);
    float sum = 0.f, a = 0.f;
    for (int c = 0; c < nc; ++c) {
        const float co = expf(base[c * stride + PA_HEAD_DIM] - mx);
        sum += base[c * stride + PA_HEAD_DIM + 1] * co;
        a += base[c * stride + d] * co;
    }
    out[(static_cast<std::size_t>(b) * num_q_heads + h) * PA_HEAD_DIM + d] = (sum > 0.f) ? a / sum : 0.f;
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    int c_target = (max_pages_per_seq * PA_PAGE_SIZE + PA_CHUNK_TOKENS - 1) / PA_CHUNK_TOKENS;
    if (c_target < 1) c_target = 1;
    if (c_target > PA_MAX_CHUNKS) c_target = PA_MAX_CHUNKS;
    const std::size_t per_chunk = static_cast<std::size_t>(batch) * num_q_heads * PA_PART_STRIDE;
    int c_cap = static_cast<int>(PA_PART_CAP / per_chunk);
    if (c_cap < 1) c_cap = 1;
    const int C = min(c_target, c_cap);

    const dim3 grid(C, batch);
    paged_attention_kernel<<<grid, 32 * PA_WARPS, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens,
                                                              g_partials, num_q_heads, num_kv_heads,
                                                              max_pages_per_seq, scale, C);
    const dim3 gridB(num_q_heads, batch);
    pa_merge_kernel<<<gridB, PA_HEAD_DIM, 0, stream>>>(g_partials, seq_lens, out, num_q_heads, C);
}
