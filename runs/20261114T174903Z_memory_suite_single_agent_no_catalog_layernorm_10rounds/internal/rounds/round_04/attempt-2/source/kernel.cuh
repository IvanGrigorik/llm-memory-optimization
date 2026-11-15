// LayerNorm (last 3 dims) as two fully parallel passes over (row, column-chunk) tiles,
// with per-row L2 blocking: pass 1 reads one row (16MB), pass 2 re-reads it from L2, so the
// input is fetched from DRAM only once (total ~544MB instead of ~800MB).
// Both streaming loops are hand-unrolled 2-way with independent accumulators so each warp
// keeps 2 (pass 1) / 6 (pass 2) loads in flight -- pass 1 was latency-limited before.
// Pass 2 walks chunks in reverse (LRU-safe) and stores stream (__stcs) to keep L2 for reuse.
// Statistics use y = x - off with a row-uniform offset off = x[row,0] (no cancellation).
// float4 vectorized when cols % 4 == 0, scalar otherwise (odd sizes / tails safe).
#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace ln_impl {
constexpr int       kThreads     = 512;
constexpr int       kMaxBlocks   = 16384;          // partial-scratch capacity
constexpr long long kGroupBytes  = 16LL << 20;     // pass-1 footprint per row group
constexpr int       kTargetBlocks = 1024;          // blocks per launch
constexpr long long kMinChunk    = 2048;

__device__ float g_part_sum[kMaxBlocks];
__device__ float g_part_sumsq[kMaxBlocks];

// Block-wide reduction of (s, q); result broadcast to every thread.
__device__ __forceinline__ void block_reduce2(float& s, float& q, float* shs, float* shq) {
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    if (lane == 0) { shs[warp] = s; shq[warp] = q; }
    __syncthreads();
    if (warp == 0) {
        s = (lane < nwarps) ? shs[lane] : 0.0f;
        q = (lane < nwarps) ? shq[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
            q += __shfl_down_sync(0xffffffffu, q, off);
        }
        if (lane == 0) { shs[0] = s; shq[0] = q; }
    }
    __syncthreads();
    s = shs[0];
    q = shq[0];
}
} // namespace ln_impl

// ---------------------------------------------------------------------------
// Pass 1: partial statistics of one tile.  blockIdx.x = row in group, blockIdx.y = chunk.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(ln_impl::kThreads)
ln_partial_kernel(const float* __restrict__ input, int row0, long long cols,
                  long long chunk, int bpr, int vec) {
    using namespace ln_impl;
    const int bd  = blockDim.x;
    const int row = row0 + blockIdx.x;
    const int c   = blockIdx.y;

    const long long start = (long long)c * chunk;
    long long end = start + chunk;
    if (end > cols) end = cols;

    const float* base = input + (size_t)row * (size_t)cols;
    const float off = base[0];                 // row-uniform offset (numerics)
    float s = 0.0f, q = 0.0f;

    if (vec) {
        const long long n4 = (end - start) >> 2;
        const float4* p = reinterpret_cast<const float4*>(base + start);
        float s2 = 0.0f, q2 = 0.0f;
        long long i = threadIdx.x;
        for (; i + bd < n4; i += 2 * bd) {          // two independent loads in flight
            const float4 v0 = p[i];
            const float4 v1 = p[i + bd];
            const float a0 = v0.x - off, b0 = v0.y - off, c0 = v0.z - off, d0 = v0.w - off;
            const float a1 = v1.x - off, b1 = v1.y - off, c1 = v1.z - off, d1 = v1.w - off;
            s  += (a0 + b0) + (c0 + d0);
            q  += (a0 * a0 + b0 * b0) + (c0 * c0 + d0 * d0);
            s2 += (a1 + b1) + (c1 + d1);
            q2 += (a1 * a1 + b1 * b1) + (c1 * c1 + d1 * d1);
        }
        for (; i < n4; i += bd) {
            const float4 v = p[i];
            const float a = v.x - off, b = v.y - off, cc = v.z - off, d = v.w - off;
            s += (a + b) + (cc + d);
            q += (a * a + b * b) + (cc * cc + d * d);
        }
        s += s2;
        q += q2;
    } else {
        for (long long i = start + threadIdx.x; i < end; i += bd) {
            const float a = base[i] - off;
            s += a;
            q += a * a;
        }
    }

    __shared__ float shs[32], shq[32];
    block_reduce2(s, q, shs, shq);
    if (threadIdx.x == 0) {
        const int idx = blockIdx.x * bpr + c;
        g_part_sum[idx]   = s;
        g_part_sumsq[idx] = q;
    }
}

// ---------------------------------------------------------------------------
// Pass 2: finish the row statistics and write the normalized tile.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(ln_impl::kThreads)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, long long cols, long long chunk, int bpr, float eps, int vec) {
    using namespace ln_impl;
    const int bd  = blockDim.x;
    const int row = row0 + blockIdx.x;
    const int c   = bpr - 1 - blockIdx.y;      // reverse: reuse freshest L2 lines first

    const float* ps = ln_impl::g_part_sum   + blockIdx.x * bpr;
    const float* pq = ln_impl::g_part_sumsq + blockIdx.x * bpr;
    float s = 0.0f, q = 0.0f;
    for (int i = threadIdx.x; i < bpr; i += bd) { s += ps[i]; q += pq[i]; }
    __shared__ float shs[32], shq[32];
    block_reduce2(s, q, shs, shq);

    const float* bin = input  + (size_t)row * (size_t)cols;
    float*       bou = output + (size_t)row * (size_t)cols;
    const float off = bin[0];

    const float inv_n = 1.0f / (float)cols;
    const float my    = s * inv_n;            // E[y]
    const float mean  = off + my;             // E[x]
    float var = q * inv_n - my * my;
    if (var < 0.0f) var = 0.0f;
    const float rstd = rsqrtf(var + eps);

    const long long start = (long long)c * chunk;
    long long end = start + chunk;
    if (end > cols) end = cols;

    if (vec) {
        const long long n4 = (end - start) >> 2;
        const float4* pi = reinterpret_cast<const float4*>(bin + start);
        const float4* pw = reinterpret_cast<const float4*>(weight + start);
        const float4* pb = reinterpret_cast<const float4*>(bias + start);
        float4*       po = reinterpret_cast<float4*>(bou + start);
        long long i = threadIdx.x;
        for (; i + bd < n4; i += 2 * bd) {          // two tiles in flight
            const float4 x0 = pi[i];
            const float4 w0 = pw[i];
            const float4 b0 = pb[i];
            const float4 x1 = pi[i + bd];
            const float4 w1 = pw[i + bd];
            const float4 b1 = pb[i + bd];
            float4 y0, y1;
            y0.x = (x0.x - mean) * rstd * w0.x + b0.x;
            y0.y = (x0.y - mean) * rstd * w0.y + b0.y;
            y0.z = (x0.z - mean) * rstd * w0.z + b0.z;
            y0.w = (x0.w - mean) * rstd * w0.w + b0.w;
            y1.x = (x1.x - mean) * rstd * w1.x + b1.x;
            y1.y = (x1.y - mean) * rstd * w1.y + b1.y;
            y1.z = (x1.z - mean) * rstd * w1.z + b1.z;
            y1.w = (x1.w - mean) * rstd * w1.w + b1.w;
            __stcs(po + i, y0);                 // streaming store: keep L2 for reuse
            __stcs(po + i + bd, y1);
        }
        for (; i < n4; i += bd) {
            const float4 x = pi[i];
            const float4 w = pw[i];
            const float4 b = pb[i];
            float4 y;
            y.x = (x.x - mean) * rstd * w.x + b.x;
            y.y = (x.y - mean) * rstd * w.y + b.y;
            y.z = (x.z - mean) * rstd * w.z + b.z;
            y.w = (x.w - mean) * rstd * w.w + b.w;
            __stcs(po + i, y);
        }
    } else {
        for (long long i = start + threadIdx.x; i < end; i += bd) {
            const float x = bin[i];
            __stcs(bou + i, (x - mean) * rstd * weight[i] + bias[i]);
        }
    }
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    using namespace ln_impl;
    if (rows <= 0 || cols <= 0) return;

    const int vec = (cols % 4 == 0) ? 1 : 0;

    // Rows per group: pass-1 read footprint kept well inside the 96MB L2 so pass 2 hits L2.
    const long long row_bytes = cols * 4;
    int group = (int)(kGroupBytes / (row_bytes > 0 ? row_bytes : 1));
    if (group < 1) group = 1;
    if (group > rows) group = rows;

    for (int r0 = 0; r0 < rows; r0 += group) {
        const int g = (rows - r0 < group) ? (rows - r0) : group;

        int bprt = kTargetBlocks / g;
        if (bprt < 1) bprt = 1;
        long long chunk = (cols + bprt - 1) / bprt;
        if (chunk < kMinChunk) chunk = (cols < kMinChunk) ? cols : kMinChunk;
        if (vec) chunk = (chunk + 3) & ~3LL;
        int bpr = (int)((cols + chunk - 1) / chunk);
        while ((long long)g * (long long)bpr > kMaxBlocks) {
            chunk <<= 1;
            if (vec) chunk = (chunk + 3) & ~3LL;
            bpr = (int)((cols + chunk - 1) / chunk);
        }

        const dim3 grid((unsigned)g, (unsigned)bpr);
        ln_partial_kernel<<<grid, kThreads, 0, stream>>>(input, r0, cols, chunk, bpr, vec);
        layernorm_kernel<<<grid, kThreads, 0, stream>>>(input, weight, bias, output,
                                                        r0, cols, chunk, bpr, eps, vec);
    }
}
