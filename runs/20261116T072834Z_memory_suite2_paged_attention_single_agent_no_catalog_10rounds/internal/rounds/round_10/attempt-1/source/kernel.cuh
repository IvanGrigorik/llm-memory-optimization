// Paged decode attention, split-KV (flash-decoding style).
//  - one warp per (query head, KV split): 16 lanes per token, 16-byte vector loads
//  - a block holds 4 query heads (one GQA group) x 2 KV splits; the two splits of each
//    head are merged in shared memory, so only one partial per head per block is written
//  - partials are sector aligned (136 floats = 17 sectors) to avoid write amplification
//  - block-uniform early out: out-of-range split blocks skip shared memory and the barrier
//  - no __syncthreads in the main loop, warp-local reductions only
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;   // tokens per KV page
constexpr int PA_HEAD_DIM = 128;   // one thread per head dimension
constexpr int PA_HEADS_PER_BLOCK = 4;
constexpr int PA_SPLITS_PER_BLOCK = 2;
constexpr int PA_WARPS = PA_HEADS_PER_BLOCK * PA_SPLITS_PER_BLOCK;
constexpr int PA_MAX_SPLITS = 32;  // KV splits per (head, sequence)
constexpr int PA_PART_SLOTS = PA_MAX_SPLITS / PA_SPLITS_PER_BLOCK;
constexpr int PA_CHUNK = 512;      // target tokens per split
constexpr int PA_PART_STRIDE = PA_HEAD_DIM + 8;  // acc[128], m, l, pad -> 17 sectors

__device__ __forceinline__ float pa_sum16(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    return x;
}

__global__ void __launch_bounds__(PA_WARPS * 32, 5)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, float* __restrict__ out, float* __restrict__ part,
                       int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hsub = warp & (PA_HEADS_PER_BLOCK - 1);
    const int ssub = warp >> 2;
    const int h = blockIdx.x * PA_HEADS_PER_BLOCK + hsub;
    const int b = blockIdx.y;
    const int split = blockIdx.z * PA_SPLITS_PER_BLOCK + ssub;

    const int len = seq_lens[b];
    int nsplit = (len + PA_CHUNK - 1) / PA_CHUNK;
    if (nsplit > PA_MAX_SPLITS) nsplit = PA_MAX_SPLITS;
    if (nsplit < 1) nsplit = 1;

    // block-uniform early out: this block owns no work at all
    if (blockIdx.x * PA_HEADS_PER_BLOCK >= num_q_heads ||
        blockIdx.z * PA_SPLITS_PER_BLOCK >= nsplit) return;

    __shared__ float sm_acc[PA_SPLITS_PER_BLOCK][PA_HEADS_PER_BLOCK][PA_HEAD_DIM];
    __shared__ float sm_stat[PA_SPLITS_PER_BLOCK][PA_HEADS_PER_BLOCK][2];

    const int chunk = (len + nsplit - 1) / nsplit;
    const int t0 = split * chunk;
    const bool active = (h < num_q_heads) && (t0 < len);
    const int half = lane >> 4;   // which token of the pair this lane serves
    const int sub = lane & 15;    // 8 head dims per lane

    float m = -1e30f, l = 0.0f, M = -1e30f, lsum = 0.0f;
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.0f;

    if (active) {
        const int t1 = min(len, t0 + chunk);
        const int kv_head = h / (num_q_heads / num_kv_heads);

        // query: 8 halves per lane, kept in FP32 registers
        const float4 qraw =
            *reinterpret_cast<const float4*>(q + (unsigned)((b * num_q_heads + h) * PA_HEAD_DIM + sub * 8));
        const __half2* qh = reinterpret_cast<const __half2*>(&qraw);
        float2 qf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) qf[i] = __half22float2(qh[i]);

        const int stride_tok = num_kv_heads * PA_HEAD_DIM;  // halves per token
        const int bt = b * max_pages_per_seq;
        const int kv_off = kv_head * PA_HEAD_DIM + sub * 8;

        int t = t0;
        while (t < t1) {
            const int page = block_table[bt + (t >> 4)];
            const int slot0 = t & 15;
            const int navail = min(PA_PAGE_SIZE - slot0, t1 - t);
            const unsigned off = (unsigned)((page * PA_PAGE_SIZE + slot0) * stride_tok + kv_off);
            const __half* kb = k_cache + off;
            const __half* vb = v_cache + off;
            int j = 0;
            for (; j + 1 < navail; j += 2) {
                const int dj = (j + half) * stride_tok;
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
                const int dj = j * stride_tok;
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

    // stage this split's state, then merge the two splits of the head in shared memory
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
        const float m0 = sm_stat[0][hsub][0], l0 = sm_stat[0][hsub][1];
        const float m1 = sm_stat[1][hsub][0], l1 = sm_stat[1][hsub][1];
        const float Mt = fmaxf(m0, m1);
        const float u0 = __expf(m0 - Mt);
        const float u1 = __expf(m1 - Mt);
        const float ls = l0 * u0 + l1 * u1;
        if (lane < 16) {
            const float4 x0a = *reinterpret_cast<const float4*>(&sm_acc[0][hsub][sub * 8]);
            const float4 x0b = *reinterpret_cast<const float4*>(&sm_acc[0][hsub][sub * 8 + 4]);
            const float4 x1a = *reinterpret_cast<const float4*>(&sm_acc[1][hsub][sub * 8]);
            const float4 x1b = *reinterpret_cast<const float4*>(&sm_acc[1][hsub][sub * 8 + 4]);
            float* pb = part + (unsigned)(((b * num_q_heads + h) * PA_PART_SLOTS + blockIdx.z) * PA_PART_STRIDE);
            *reinterpret_cast<float4*>(pb + sub * 8) =
                make_float4(x0a.x * u0 + x1a.x * u1, x0a.y * u0 + x1a.y * u1, x0a.z * u0 + x1a.z * u1,
                            x0a.w * u0 + x1a.w * u1);
            *reinterpret_cast<float4*>(pb + sub * 8 + 4) =
                make_float4(x0b.x * u0 + x1b.x * u1, x0b.y * u0 + x1b.y * u1, x0b.z * u0 + x1b.z * u1,
                            x0b.w * u0 + x1b.w * u1);
            if (sub == 0) {
                pb[PA_HEAD_DIM] = Mt;
                pb[PA_HEAD_DIM + 1] = ls;
            }
        }
    }
}

// Merge the per-split-pair partial results in one online-softmax pass.
// Two (b,h) pairs per 256-thread block (128 threads each) -> half as many blocks.
__global__ void paged_attention_combine_kernel(const float* __restrict__ part, const int* __restrict__ seq_lens,
                                               float* __restrict__ out, int num_q_heads, int batch) {
    const int pair = blockIdx.x * 2 + (threadIdx.x >> 7);
    if (pair >= batch * num_q_heads) return;
    const int d = threadIdx.x & 127;
    const int h = pair % num_q_heads;
    const int b = pair / num_q_heads;
    const unsigned o = (unsigned)(pair * PA_HEAD_DIM + d);
    const int len = seq_lens[b];
    if (len <= 0) {
        out[o] = 0.0f;
        return;
    }
    int nsplit = (len + PA_CHUNK - 1) / PA_CHUNK;
    if (nsplit > PA_MAX_SPLITS) nsplit = PA_MAX_SPLITS;
    if (nsplit < 1) nsplit = 1;
    const int nslots = (nsplit + PA_SPLITS_PER_BLOCK - 1) / PA_SPLITS_PER_BLOCK;
    const float* pb = part + (unsigned)(pair * PA_PART_SLOTS * PA_PART_STRIDE);
    float M = -1e30f, lsum = 0.0f, acc = 0.0f;
    for (int j = 0; j < nslots; ++j) {
        const float mj = pb[j * PA_PART_STRIDE + PA_HEAD_DIM];
        const float mn = fmaxf(M, mj);
        const float c = __expf(M - mn);
        const float w = __expf(mj - mn);
        lsum = lsum * c + pb[j * PA_PART_STRIDE + PA_HEAD_DIM + 1] * w;
        acc = acc * c + pb[j * PA_PART_STRIDE + d] * w;
        M = mn;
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
    const int npairs = batch * num_q_heads;
    paged_attention_combine_kernel<<<(npairs + 1) / 2, 256, 0, stream>>>(part, seq_lens, out, num_q_heads, batch);
}
