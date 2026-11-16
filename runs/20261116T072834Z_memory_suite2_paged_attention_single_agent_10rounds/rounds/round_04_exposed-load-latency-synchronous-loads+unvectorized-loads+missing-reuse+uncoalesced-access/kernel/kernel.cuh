// Paged-KV decode attention, split-K over tokens; warp = kv head.
// 16 B per lane (uint4 = 8 halves): one warp instruction covers 512 B of K/V (two token rows),
// lanes 0-15 serve token t, lanes 16-31 token t+1, merged by a lane^16 shuffle at the end.
// q is staged in 8 KB of shared memory (one LDS.128 per q head per iteration) to keep the
// per-thread state small enough for 4 blocks/SM without spilling.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;                  // tokens per KV page
constexpr int PA_HEAD_DIM = 128;                  // head dimension
constexpr int PA_WARPS = 8;                       // warps per block = kv heads read in lockstep
constexpr int PA_MAX_G = 4;                       // q heads per kv head held in registers
constexpr int PA_LANE_DIMS = 8;                   // halves per lane: 16 lanes cover one token
constexpr int PA_PART_STRIDE = PA_HEAD_DIM + 4;   // 132 floats, keeps 16 B stores aligned
constexpr int PA_CHUNK_TOKENS = 1024;             // target tokens per block
constexpr int PA_MAX_CHUNKS = 64;
constexpr int PA_PART_CAP = 5 * 1024 * 1024;      // scratch floats (20 MB)
constexpr float PA_NEG_INF = -1.0e30f;

union PA_U4 { uint4 u; __half2 h[4]; };

__device__ __align__(16) float g_partials[PA_PART_CAP];

// sum over the 16 lanes of one half-warp (the two halves hold different tokens)
__device__ __forceinline__ float pa_half_sum(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 16);
    return v;
}

__global__ void __launch_bounds__(32 * PA_WARPS, 4)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, float* __restrict__ partials,
                       int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                       int num_chunks) {
    __shared__ __half qs[PA_WARPS * PA_MAX_G * PA_HEAD_DIM];   // 8 KB
    const int b = blockIdx.y, ci = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int half = lane >> 4, hl = lane & 15;
    const int len = seq_lens[b];
    const int chunk = (len + num_chunks - 1) / num_chunks;
    const int t0 = ci * chunk;
    const int t1 = min(len, t0 + chunk);
    if (t1 <= t0) return;                       // empty chunk; the merge kernel skips it too
    const int G = num_q_heads / num_kv_heads;
    const int bt = b * max_pages_per_seq;
    const int dbase = hl * PA_LANE_DIMS;
    const int pgbase = (b * num_chunks + ci) * num_q_heads;
    const int nkv_iter = (num_kv_heads + PA_WARPS - 1) / PA_WARPS;

    for (int kvi = 0; kvi < nkv_iter; ++kvi) {
        const int kvw = warp + kvi * PA_WARPS;
        const bool active = kvw < num_kv_heads;
        const int kvh = active ? kvw : (num_kv_heads - 1);
        const int h0 = kvh * G;
        for (int g0 = 0; g0 < G; g0 += PA_MAX_G) {
            const int gn = min(PA_MAX_G, G - g0);
            // cooperative staging of this warp set's q heads into shared memory
            const int nq4 = PA_WARPS * gn * (PA_HEAD_DIM / 8);
            for (int e = tid; e < nq4; e += blockDim.x) {
                const int w = e / (gn * 16);
                const int rem = e - w * (gn * 16);
                const int i = rem >> 4;
                const int d = (rem & 15) * PA_LANE_DIMS;
                const int wsrc = min(w + kvi * PA_WARPS, num_kv_heads - 1);
                const int hh = wsrc * G + g0 + i;
                *reinterpret_cast<uint4*>(qs + (w * gn + i) * PA_HEAD_DIM + d) =
                    *reinterpret_cast<const uint4*>(
                        q + (static_cast<std::size_t>(b) * num_q_heads + hh) * PA_HEAD_DIM + d);
            }
            __syncthreads();

            if (active) {
                const __half* qw = qs + (warp * gn) * PA_HEAD_DIM + dbase;
                float acc[PA_MAX_G][PA_LANE_DIMS];
                float m[PA_MAX_G], l[PA_MAX_G];
#pragma unroll
                for (int i = 0; i < PA_MAX_G; ++i) {
                    m[i] = PA_NEG_INF;
                    l[i] = 0.f;
#pragma unroll
                    for (int d = 0; d < PA_LANE_DIMS; ++d) acc[i][d] = 0.f;
                }

                for (int t = t0; t < t1; t += 2) {
                    const int myt = t + half;
                    const bool valid = myt < t1;
                    const int mt = valid ? myt : (t1 - 1);
                    const int pg = block_table[bt + (mt >> 4)];
                    const std::size_t o =
                        ((static_cast<std::size_t>(pg * PA_PAGE_SIZE + (mt & 15)) * num_kv_heads) + kvh) * PA_HEAD_DIM + dbase;
                    PA_U4 kk, vv;
                    kk.u = *reinterpret_cast<const uint4*>(k_cache + o);
                    vv.u = *reinterpret_cast<const uint4*>(v_cache + o);
                    float kf[PA_LANE_DIMS], vf[PA_LANE_DIMS];
                    {
                        const float2 a = __half22float2(kk.h[0]), b2 = __half22float2(kk.h[1]);
                        const float2 c = __half22float2(kk.h[2]), d2 = __half22float2(kk.h[3]);
                        kf[0]=a.x; kf[1]=a.y; kf[2]=b2.x; kf[3]=b2.y;
                        kf[4]=c.x; kf[5]=c.y; kf[6]=d2.x; kf[7]=d2.y;
                    }
                    {
                        const float2 a = __half22float2(vv.h[0]), b2 = __half22float2(vv.h[1]);
                        const float2 c = __half22float2(vv.h[2]), d2 = __half22float2(vv.h[3]);
                        vf[0]=a.x; vf[1]=a.y; vf[2]=b2.x; vf[3]=b2.y;
                        vf[4]=c.x; vf[5]=c.y; vf[6]=d2.x; vf[7]=d2.y;
                    }
#pragma unroll
                    for (int i = 0; i < PA_MAX_G; ++i) {
                        if (i < gn) {
                            PA_U4 qq;
                            qq.u = *reinterpret_cast<const uint4*>(qw + i * PA_HEAD_DIM);
                            const float2 q0 = __half22float2(qq.h[0]), q1 = __half22float2(qq.h[1]);
                            const float2 q2 = __half22float2(qq.h[2]), q3 = __half22float2(qq.h[3]);
                            float d = q0.x*kf[0] + q0.y*kf[1] + q1.x*kf[2] + q1.y*kf[3]
                                    + q2.x*kf[4] + q2.y*kf[5] + q3.x*kf[6] + q3.y*kf[7];
                            d = pa_half_sum(d) * scale;
                            if (valid) {
                                const float mn = fmaxf(m[i], d);
                                const float corr = expf(m[i] - mn);
                                const float p = expf(d - mn);
                                m[i] = mn;
                                l[i] = l[i] * corr + p;
#pragma unroll
                                for (int dd = 0; dd < PA_LANE_DIMS; ++dd) acc[i][dd] = acc[i][dd] * corr + p * vf[dd];
                            }
                        }
                    }
                }

                // merge the two half-warp token streams (lane and lane^16), store the partials
#pragma unroll
                for (int i = 0; i < gn; ++i) {
                    const float mp = __shfl_xor_sync(0xffffffffu, m[i], 16);
                    const float lp = __shfl_xor_sync(0xffffffffu, l[i], 16);
                    const float mx = fmaxf(m[i], mp);
                    const float c0 = expf(m[i] - mx);
                    const float c1 = expf(mp - mx);
                    const float sum = l[i] * c0 + lp * c1;
                    float a[PA_LANE_DIMS];
#pragma unroll
                    for (int dd = 0; dd < PA_LANE_DIMS; ++dd) {
                        const float ap = __shfl_xor_sync(0xffffffffu, acc[i][dd], 16);
                        a[dd] = acc[i][dd] * c0 + ap * c1;
                    }
                    if (half == 0) {
                        const std::size_t pbase = static_cast<std::size_t>(pgbase + h0 + g0 + i) * PA_PART_STRIDE;
                        *reinterpret_cast<float4*>(partials + pbase + dbase) = make_float4(a[0], a[1], a[2], a[3]);
                        *reinterpret_cast<float4*>(partials + pbase + dbase + 4) = make_float4(a[4], a[5], a[6], a[7]);
                        if (hl == 0) { partials[pbase + PA_HEAD_DIM] = mx; partials[pbase + PA_HEAD_DIM + 1] = sum; }
                    }
                }
            }
            __syncthreads();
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
