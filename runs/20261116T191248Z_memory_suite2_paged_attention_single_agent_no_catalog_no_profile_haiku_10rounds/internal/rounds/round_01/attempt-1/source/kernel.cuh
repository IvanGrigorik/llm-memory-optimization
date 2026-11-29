// Paged KV decode attention, round 1: one block per (kv head, sequence, group of 4 q heads).
// 256 threads = 8 warps; each warp runs 2 token streams (16 lanes per token, 8 dims per lane, 16B loads).
// A block walks pages k: stream sidx handles token k*16+sidx, so the page index is shared by all streams.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

constexpr int PA_PAGE_SIZE = 16;   // tokens per KV page
constexpr int PA_HEAD_DIM = 128;   // head dimension
constexpr int PA_THREADS = 256;    // 8 warps
constexpr int PA_WARPS = PA_THREADS / 32;
constexpr int PA_HPB = 4;          // query heads per block (share the same K/V loads)
constexpr int PA_UNROLL = 4;       // pages per unrolled iteration (memory-level parallelism)

__device__ __forceinline__ void pa_unpack8(const uint4& v, float* f) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(h2[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

__global__ void __launch_bounds__(PA_THREADS)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                       int num_kv_heads, int max_pages_per_seq, float scale) {
    const int kvh = blockIdx.x, b = blockIdx.y;
    const int G = num_q_heads / num_kv_heads;
    const int hbase = blockIdx.z * PA_HPB;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = lane >> 4, j = lane & 15;
    const int sidx = warp * 2 + slot;  // token offset inside a page handled by this lane group

    __shared__ float sAcc[PA_WARPS][PA_HPB][PA_HEAD_DIM];
    __shared__ float sM[PA_WARPS][PA_HPB], sL[PA_WARPS][PA_HPB];

    const int len = seq_lens[b];

    // q for this lane's 8 dims, pre-scaled
    float qf[PA_HPB][8];
#pragma unroll
    for (int h = 0; h < PA_HPB; ++h) {
        const int qh = hbase + h;
        if (qh < G) {
            const size_t off = ((size_t)b * num_q_heads + kvh * G + qh) * PA_HEAD_DIM + j * 8;
            float tmp[8];
            pa_unpack8(*reinterpret_cast<const uint4*>(q + off), tmp);
#pragma unroll
            for (int e = 0; e < 8; ++e) qf[h][e] = tmp[e] * scale;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) qf[h][e] = 0.f;
        }
    }

    float m[PA_HPB], l[PA_HPB], acc[PA_HPB][8];
#pragma unroll
    for (int h = 0; h < PA_HPB; ++h) {
        m[h] = -1e30f;
        l[h] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[h][e] = 0.f;
    }

    const int* bt = block_table + (size_t)b * max_pages_per_seq;
    const int nk = (len + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k0 = 0; k0 < nk; k0 += PA_UNROLL) {
        int pages[PA_UNROLL];
        bool ok[PA_UNROLL];
        uint4 kr[PA_UNROLL], vr[PA_UNROLL];
#pragma unroll
        for (int u = 0; u < PA_UNROLL; ++u) {
            const int k = k0 + u;
            const int kc = min(k, nk - 1);  // always a valid page entry
            pages[u] = bt[kc];
            ok[u] = (k < nk) && (k * PA_PAGE_SIZE + sidx < len);
        }
#pragma unroll
        for (int u = 0; u < PA_UNROLL; ++u) {
            const size_t idx =
                (((size_t)pages[u] * PA_PAGE_SIZE + sidx) * num_kv_heads + kvh) * PA_HEAD_DIM + j * 8;
            const uint4 kk = *reinterpret_cast<const uint4*>(k_cache + idx);
            const uint4 vv = *reinterpret_cast<const uint4*>(v_cache + idx);
            kr[u] = ok[u] ? kk : zero4;
            vr[u] = ok[u] ? vv : zero4;
        }
#pragma unroll
        for (int u = 0; u < PA_UNROLL; ++u) {
            float kf[8], vf[8];
            pa_unpack8(kr[u], kf);
            pa_unpack8(vr[u], vf);
            float s[PA_HPB];
#pragma unroll
            for (int h = 0; h < PA_HPB; ++h) {
                float d = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) d += qf[h][e] * kf[e];
                s[h] = d;
            }
            // reduce across the 16 lanes holding one token
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
                for (int h = 0; h < PA_HPB; ++h) s[h] += __shfl_xor_sync(0xffffffffu, s[h], off);
            }
#pragma unroll
            for (int h = 0; h < PA_HPB; ++h) {
                const float sc = ok[u] ? s[h] : -1e30f;
                const float mn = fmaxf(m[h], sc);
                const float corr = expf(m[h] - mn);
                const float p = ok[u] ? expf(sc - mn) : 0.f;
                l[h] = l[h] * corr + p;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[h][e] = acc[h][e] * corr + p * vf[e];
                m[h] = mn;
            }
        }
    }

    // merge the two token streams inside each warp
#pragma unroll
    for (int h = 0; h < PA_HPB; ++h) {
        const float mo = __shfl_xor_sync(0xffffffffu, m[h], 16);
        const float lo = __shfl_xor_sync(0xffffffffu, l[h], 16);
        const float M = fmaxf(m[h], mo);
        const float a = expf(m[h] - M), bb = expf(mo - M);
        l[h] = l[h] * a + lo * bb;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float ao = __shfl_xor_sync(0xffffffffu, acc[h][e], 16);
            acc[h][e] = acc[h][e] * a + ao * bb;
        }
        m[h] = M;
    }
    if (slot == 0) {
#pragma unroll
        for (int h = 0; h < PA_HPB; ++h) {
#pragma unroll
            for (int e = 0; e < 8; ++e) sAcc[warp][h][j * 8 + e] = acc[h][e];
        }
        if (j == 0) {
#pragma unroll
            for (int h = 0; h < PA_HPB; ++h) {
                sM[warp][h] = m[h];
                sL[warp][h] = l[h];
            }
        }
    }
    __syncthreads();

    // merge across warps and write
    for (int idx = tid; idx < PA_HPB * PA_HEAD_DIM; idx += PA_THREADS) {
        const int h = idx / PA_HEAD_DIM, d = idx % PA_HEAD_DIM;
        const int qh = hbase + h;
        if (qh >= G) continue;
        float M = -1e30f;
#pragma unroll
        for (int w = 0; w < PA_WARPS; ++w) M = fmaxf(M, sM[w][h]);
        float L = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < PA_WARPS; ++w) {
            const float sc = expf(sM[w][h] - M);
            L += sL[w][h] * sc;
            O += sAcc[w][h][d] * sc;
        }
        out[((size_t)b * num_q_heads + kvh * G + qh) * PA_HEAD_DIM + d] = (L > 0.f) ? O / L : 0.f;
    }
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const int G = num_q_heads / num_kv_heads;
    const dim3 grid(num_kv_heads, batch, (G + PA_HPB - 1) / PA_HPB);
    paged_attention_kernel<<<grid, PA_THREADS, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                            num_q_heads, num_kv_heads, max_pages_per_seq, scale);
}
