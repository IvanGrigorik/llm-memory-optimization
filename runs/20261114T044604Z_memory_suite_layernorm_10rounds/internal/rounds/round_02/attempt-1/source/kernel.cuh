// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Round 2 rewrite of round 1.
// Changes: removed the global double atomics + per-launch memset (round 1's cross-block
// exchange). Each block now writes one deterministic (sum, sumsq) partial per (row, chunk)
// and the normalize kernel reduces the <=128 partials of its own row itself, so no atomics,
// no zeroing pass and no contention. Grid is (row, chunk) so blocks sharing a weight/bias
// slice run back-to-back and hit L2. Block reduction is warp-shuffle based; both streaming
// loops issue four independent float4 loads per iteration to hide load latency.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int LN_THREADS = 256;
constexpr int LN_MAX_CHUNKS = 128;
constexpr int LN_MAX_ROWS = 512;
constexpr int LN_WARPS = LN_THREADS / 32;

// One (sum, sumsq) pair per (row, chunk). Written, never atomically accumulated.
__device__ float g_part[2 * LN_MAX_ROWS * LN_MAX_CHUNKS];

__device__ __forceinline__ float ln_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Block-wide (sum, sumsq) reduction: warp shuffles -> shared -> warp 0. Thread 0 holds the total.
__device__ __forceinline__ void ln_block_sum2(float& s, float& q, float* sh) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    s = ln_warp_sum(s);
    q = ln_warp_sum(q);
    if (lane == 0) {
        sh[2 * wid] = s;
        sh[2 * wid + 1] = q;
    }
    __syncthreads();
    if (wid == 0) {
        s = (lane < LN_WARPS) ? sh[2 * lane] : 0.0f;
        q = (lane < LN_WARPS) ? sh[2 * lane + 1] : 0.0f;
        s = ln_warp_sum(s);
        q = ln_warp_sum(q);
    }
}

__device__ __forceinline__ void ln_acc(const float4 x, float& s, float& q) {
    s += (x.x + x.y) + (x.z + x.w);
    q += (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
}

// Pass 1: per (row, chunk) partial sum / sum-of-squares. blockIdx.x = local row, blockIdx.y = chunk.
__global__ void layernorm_partial_kernel(const float* __restrict__ input, int row0, int nrows,
                                         long long cols, long long nvec, int chunks,
                                         float* __restrict__ part) {
    __shared__ float sh[2 * LN_WARPS];
    const int tid = threadIdx.x;
    const int rl = blockIdx.x;
    const int chunk = blockIdx.y;
    if (rl >= nrows) return;

    const float* __restrict__ row = input + (long long)(row0 + rl) * cols;
    float s = 0.0f, q = 0.0f;

    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / chunks;
        const long long v1 = nvec * (long long)(chunk + 1) / chunks;
        const float4* __restrict__ p = reinterpret_cast<const float4*>(row);
        const long long step = LN_THREADS;
        long long v = v0 + tid;
        // Four independent loads in flight per iteration (load-latency hiding).
        for (; v + 3 * step < v1; v += 4 * step) {
            const float4 a = p[v];
            const float4 b = p[v + step];
            const float4 c = p[v + 2 * step];
            const float4 d = p[v + 3 * step];
            ln_acc(a, s, q);
            ln_acc(b, s, q);
            ln_acc(c, s, q);
            ln_acc(d, s, q);
        }
        for (; v < v1; v += step) ln_acc(p[v], s, q);
    } else {
        const long long c0 = cols * (long long)chunk / chunks;
        const long long c1 = cols * (long long)(chunk + 1) / chunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS) {
            const float x = row[c];
            s += x;
            q += x * x;
        }
    }

    ln_block_sum2(s, q, sh);
    if (tid == 0) {
        part[2 * (rl * chunks + chunk)] = s;
        part[2 * (rl * chunks + chunk) + 1] = q;
    }
}

// Pass 2: reduce this row's partials -> mean/rstd, then normalize one chunk.
__global__ void layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                                 const float* __restrict__ bias, float* __restrict__ output,
                                 int row0, int nrows, long long cols, float eps,
                                 long long nvec, int chunks, const float* __restrict__ part) {
    __shared__ float sh[2 * LN_WARPS];
    __shared__ float s_mean, s_inv;
    const int tid = threadIdx.x;
    const int rl = blockIdx.x;
    const int chunk = blockIdx.y;
    if (rl >= nrows) return;

    float ps = 0.0f, pq = 0.0f;
    for (int c = tid; c < chunks; c += LN_THREADS) {
        ps += part[2 * (rl * chunks + c)];
        pq += part[2 * (rl * chunks + c) + 1];
    }
    ln_block_sum2(ps, pq, sh);
    if (tid == 0) {
        const double mean = (double)ps / (double)cols;
        double var = (double)pq / (double)cols - mean * mean;
        if (var < 0.0) var = 0.0;
        s_mean = (float)mean;
        s_inv = rsqrtf((float)var + eps);
    }
    __syncthreads();
    const float m = s_mean;
    const float iv = s_inv;

    const long long off = (long long)(row0 + rl) * cols;
    const float* __restrict__ row = input + off;
    float* __restrict__ orow = output + off;

    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / chunks;
        const long long v1 = nvec * (long long)(chunk + 1) / chunks;
        const float4* __restrict__ ip = reinterpret_cast<const float4*>(row);
        float4* __restrict__ op = reinterpret_cast<float4*>(orow);
        const float4* __restrict__ wp = reinterpret_cast<const float4*>(weight);
        const float4* __restrict__ bp = reinterpret_cast<const float4*>(bias);
        long long v = v0 + tid;
#pragma unroll 4
        for (; v < v1; v += LN_THREADS) {
            const float4 x = ip[v];
            const float4 w = wp[v];
            const float4 b = bp[v];
            float4 y;
            y.x = (x.x - m) * iv * w.x + b.x;
            y.y = (x.y - m) * iv * w.y + b.y;
            y.z = (x.z - m) * iv * w.z + b.z;
            y.w = (x.w - m) * iv * w.w + b.w;
            op[v] = y;
        }
    } else {
        const long long c0 = cols * (long long)chunk / chunks;
        const long long c1 = cols * (long long)(chunk + 1) / chunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS)
            orow[c] = (row[c] - m) * iv * weight[c] + bias[c];
    }
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const bool aligned =
        ((((uintptr_t)input | (uintptr_t)output | (uintptr_t)weight | (uintptr_t)bias) & 15u) == 0);
    const long long nvec = (aligned && ((cols & 3) == 0)) ? (cols >> 2) : 0;
    const long long units = (nvec > 0) ? nvec : cols;
    long long want = units / (LN_THREADS * 2);
    if (want < 1) want = 1;
    if (want > LN_MAX_CHUNKS) want = LN_MAX_CHUNKS;
    const int chunks = (int)want;

    for (int r0 = 0; r0 < rows; r0 += LN_MAX_ROWS) {
        const int rn = (rows - r0 < LN_MAX_ROWS) ? (rows - r0) : LN_MAX_ROWS;
        const dim3 grid((unsigned)rn, (unsigned)chunks);
        layernorm_partial_kernel<<<grid, LN_THREADS, 0, stream>>>(input, r0, rn, cols, nvec, chunks, g_part);
        layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                         nvec, chunks, g_part);
    }
}
