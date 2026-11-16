// Paged decode attention, split-KV (flash-decoding style).
//  - one warp per (query head, KV split): 16 lanes per token, 16-byte vector loads
//  - a block holds 4 query heads (one GQA group) x 4 KV splits; the four splits of each
//    head are merged in shared memory, so only one partial per head per block is written
//  - no __syncthreads in the main loop, warp-local reductions only
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;   // tokens per KV page
constexpr int PA_HEAD_DIM = 128;   // one thread per head dimension
constexpr int PA_HEADS_PER_BLOCK = 4;
constexpr int PA_SPLITS_PER_BLOCK = 4;
constexpr int PA_WARPS = PA_HEADS_PER_BLOCK * PA_SPLITS_PER_BLOCK;
constexpr int PA_MAX_SPLITS = 32;  // KV splits per (head, sequence)
constexpr int PA_PART_SLOTS = PA_MAX_SPLITS / PA_SPLITS_PER_BLOCK;
constexpr int PA_CHUNK = 512;      // target tokens per split
constexpr int PA_PART_STRIDE = PA_HEAD_DIM + 4;  // acc[128], m, l, pad

__device__ __forceinline__ float pa_sum16(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    return x;
}

__global__ void __launch_bounds__(PA_WARPS * 32, 2)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, float* __restrict__ out, float* __restrict__ part,
                       int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale) {
    __shared__ float sm_acc[PA_SPLITS_PER_BLOCK][PA_HEADS_PER_BLOCK][PA_HEAD_DIM];
    __shared__ float sm_stat[PA_SPLITS_PER_BLOCK][PA_HEADS_PER_BLOCK][2];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hsub = warp & (PA_HEADS_PER_BLOCK - 1);
    const int ssub = warp >> 2;
    const int h = blockIdx.x * PA_HEADS_PER_BLOCK + hsub;
    const int b = blockIdx.y;
    const int split = blockIdx.z * PA_SPLITS_PER_BLOCK + ssub;
    const int half = lane >> 4;   // which token of the pair this lane serves
    const int sub = lane & 15;    // 8 head dims per lane

    const int len = seq_lens[b];
    int nsplit = (len + PA_CHUNK - 1) / PA_CHUNK;
    if (nsplit > PA_MAX_SPLITS) nsplit = PA_MAX_SPLITS;
    if (nsplit < 1) nsplit = 1;
    const int chunk = (len + nsplit - 1) / nsplit;
    const int t0 = split * chunk;
    const bool active = (h < num_q_heads) && (t0 < len);

    float m = -1e30f, l = 0.0f, M = -1e30f, lsum = 0.0f;
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.0f;

    if (active) {
        const int t1 = min(len, t0 + chunk);
        const int kv_head = h / (num_q_heads / num_kv_heads);

        // query: 8 halves per lane, kept in FP32 registers
        const float4 qraw =
            *reinterpret_cast<const float4*>(q + ((std::size_t)b * num_q_heads + h) * PA_HEAD_DIM + sub * 8);
        const __half2* qh = reinterpret_cast<const __half2*>(&qraw);
        float2 qf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) qf[i] = __half22float2(qh[i]);

        const long stride_tok = (long)num_kv_heads * PA_HEAD_DIM;  // halves per token
        const int bt = b * max_pages_per_seq;

        int t = t0;
        while (t < t1) {
            const int page = block_table[bt + (t >> 4)];
            const int slot0 = t & 15;
            const int navail = min(PA_PAGE_SIZE - slot0, t1 - t);
            const std::size_t off = ((std::size_t)page * PA_PAGE_SIZE + slot0) * (std::size_t)stride_tok +
                                    (std::size_t)kv_head * PA_HEAD_DIM + (std::size_t)sub * 8;
            const __half* kb = k_cache + off;
            const __half* vb = v_cache + off;
            int j = 0;
            for (; j + 1 < navail; j += 2) {
                const long dj = (long)(j + half) * stride_tok;
                const float4 kraw = *reinterpret_cast<const float4*>(kb + dj);
                const float4 vraw = *reinterpret_cast<const float4*>(vb + dj);
                const __half2* kh = reinterpret_cast<const __half2*>(&kraw);
                const __half2* vh = reinterpret_cast<const __half2*>(&vraw);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 kf = __half22float2(kh[i]);
                    dot = fmaf(kf.x, qf[i].x, dot);
                    dot = fmaf(kf.y, qf[i].y, dot);
                }
                const float s = pa_sum16(dot) * scale;
                const float mn = fmaxf(m, s);
                const float corr = __expf(m - mn);
                const float p = __expf(s - mn);
                l = l * corr + p;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 vf = __half22float2(vh[i]);
                    a[2 * i] = a[2 * i] * corr + p * vf.x;
                    a[2 * i + 1] = a[2 * i + 1] * corr + p * vf.y;
                }
                m = mn;
            }
            if (j < navail) {  // odd leftover token: upper half-warp is masked out
                const long dj = (long)j * stride_tok;
                const float4 kraw = *reinterpret_cast<const float4*>(kb + dj);
                const float4 vraw = *reinterpret_cast<const float4*>(vb + dj);
                const __half2* kh = reinterpret_cast<const __half2*>(&kraw);
                const __half2* vh = reinterpret_cast<const __half2*>(&vraw);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 kf = __half22float2(kh[i]);
                    dot = fmaf(kf.x, qf[i].x, dot);
                    dot = fmaf(kf.y, qf[i].y, dot);
                }
                const float dsum = pa_sum16(dot);   // full warp converged here
                const float s = (half == 0) ? dsum * scale : -INFINITY;
                const float mn = fmaxf(m, s);
                const float corr = __expf(m - mn);
                const float p = __expf(s - mn);
                l = l * corr + p;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 vf = __half22float2(vh[i]);
                    a[2 * i] = a[2 * i] * corr + p * vf.x;
                    a[2 * i + 1] = a[2 * i + 1] * corr + p * vf.y;
                }
                m = mn;
            }
            t += navail;
        }

        // merge the two half-warp states (same head, same 8 dims)
        const float mo = __shfl_xor_sync(0xffffffffu, m, 16);
        const float lo = __shfl_xor_sync(0xffffffffu, l, 16);
        M = fmaxf(m, mo);
        const float w0 = __expf(m - M);
        const float w1 = __expf(mo - M);
        lsum = l * w0 + lo * w1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, a[i], 16);
            a[i] = a[i] * w0 + o * w1;
        }
    }

    // stage this split's state, then merge all splits of the head in shared memory
    if (lane < 16) {
        *reinterpret_cast<float4*>(&sm_acc[ssub][hsub][sub * 8]) = make_float4(a[0], a[1], a[2], a[3]);
        *reinterpret_cast<float4*>(&sm_acc[ssub][hsub][sub * 8 + 4]) = make_float4(a[4], a[5], a[6], a[7]);
        if (sub == 0) {
            sm_stat[ssub][hsub][0] = M;
            sm_stat[ssub][hsub][1] = lsum;
        }
    }
    __syncthreads();

    if (ssub == 0 && active) {
        float mt = -1e30f;
#pragma unroll
        for (int k = 0; k < PA_SPLITS_PER_BLOCK; ++k) mt = fmaxf(mt, sm_stat[k][hsub][0]);
        float ls = 0.0f;
        float u[PA_SPLITS_PER_BLOCK];
#pragma unroll
        for (int k = 0; k < PA_SPLITS_PER_BLOCK; ++k) {
            u[k] = __expf(sm_stat[k][hsub][0] - mt);
            ls += sm_stat[k][hsub][1] * u[k];
        }
        if (lane < 16) {
            float4 y0 = make_float4(0.f, 0.f, 0.f, 0.f), y1 = y0;
#pragma unroll
            for (int k = 0; k < PA_SPLITS_PER_BLOCK; ++k) {
                const float4 x0 = *reinterpret_cast<const float4*>(&sm_acc[k][hsub][sub * 8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&sm_acc[k][hsub][sub * 8 + 4]);
                y0.x += x0.x * u[k];
                y0.y += x0.y * u[k];
                y0.z += x0.z * u[k];
                y0.w += x0.w * u[k];
                y1.x += x1.x * u[k];
                y1.y += x1.y * u[k];
                y1.z += x1.z * u[k];
                y1.w += x1.w * u[k];
            }
            float* pb = part + (((std::size_t)b * num_q_heads + h) * PA_PART_SLOTS + blockIdx.z) * PA_PART_STRIDE;
            *reinterpret_cast<float4*>(pb + sub * 8) = y0;
            *reinterpret_cast<float4*>(pb + sub * 8 + 4) = y1;
            if (sub == 0) {
                pb[PA_HEAD_DIM] = mt;
                pb[PA_HEAD_DIM + 1] = ls;
            }
        }
    }
}

// Merge the per-slot partial results.
__global__ void paged_attention_combine_kernel(const float* __restrict__ part, const int* __restrict__ seq_lens,
                                               float* __restrict__ out, int num_q_heads, int batch) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const std::size_t o = ((std::size_t)b * num_q_heads + h) * PA_HEAD_DIM + d;
    const int len = seq_lens[b];
    if (len <= 0) {
        out[o] = 0.0f;
        return;
    }
    int nsplit = (len + PA_CHUNK - 1) / PA_CHUNK;
    if (nsplit > PA_MAX_SPLITS) nsplit = PA_MAX_SPLITS;
    if (nsplit < 1) nsplit = 1;
    const int nslots = (nsplit + PA_SPLITS_PER_BLOCK - 1) / PA_SPLITS_PER_BLOCK;
    const float* pb = part + ((std::size_t)b * num_q_heads + h) * PA_PART_SLOTS * PA_PART_STRIDE;
    float M = -INFINITY;
    for (int j = 0; j < nslots; ++j) M = fmaxf(M, pb[j * PA_PART_STRIDE + PA_HEAD_DIM]);
    float lsum = 0.0f, acc = 0.0f;
    for (int j = 0; j < nslots; ++j) {
        const float w = __expf(pb[j * PA_PART_STRIDE + PA_HEAD_DIM] - M);
        lsum += pb[j * PA_PART_STRIDE + PA_HEAD_DIM + 1] * w;
        acc += pb[j * PA_PART_STRIDE + d] * w;
    }
    out[o] = (lsum > 0.0f) ? acc / lsum : 0.0f;
}

inline float* pa_workspace(std::size_t n) {
    static float* ptr = nullptr;
    static std::size_t cap = 0;
    if (n > cap) {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(float)) == cudaSuccess) {
            cudaMemset(ptr, 0, n * sizeof(float));
            cap = n;
        }
    }
    return ptr;
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    float* part = pa_workspace((std::size_t)batch * num_q_heads * PA_PART_SLOTS * PA_PART_STRIDE);
    const dim3 grid((num_q_heads + PA_HEADS_PER_BLOCK - 1) / PA_HEADS_PER_BLOCK, batch, PA_PART_SLOTS);
    paged_attention_kernel<<<grid, PA_WARPS * 32, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                              part, num_q_heads, num_kv_heads, max_pages_per_seq,
                                                              scale);
    const dim3 cgrid(num_q_heads, batch);
    paged_attention_combine_kernel<<<cgrid, PA_HEAD_DIM, 0, stream>>>(part, seq_lens, out, num_q_heads, batch);
}
