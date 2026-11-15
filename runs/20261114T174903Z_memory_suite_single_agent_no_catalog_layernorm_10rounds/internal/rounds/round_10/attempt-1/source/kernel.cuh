// LayerNorm (last 3 dims), two-pass, fully parallel over (row, column-chunk) tiles.
// Per-row L2 blocking: one row (16MB) is read by the statistics pass and immediately re-read
// from L2 by the normalize pass, so the input is fetched from DRAM only once (~544MB total).
// The two passes are software-pipelined into ONE kernel launch per row: blockIdx.x==0
// normalizes row r-1 while blockIdx.x==1 accumulates the statistics of row r.  That halves
// the launch count (rows+1 instead of 2*rows) and overlaps the read and write streams, which
// measured faster than a pure read stream (845 vs 792 GB/s).
// Both roles walk chunks in the SAME (forward) direction, so the region already consumed in
// row r-1 is replaced by the region just filled in row r -> live set stays ~1 row + w/b (48MB),
// the footprint that is known to survive in L2 (opposite directions would need ~80MB).
// Partials are double-buffered by row parity (the roles never alias) and interleaved float2.
// Statistics use y = x - off with off = x[row,0] (no cancellation).
// float4 vectorized when cols % 4 == 0, scalar otherwise (odd sizes / tails safe).
#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace ln_impl {
constexpr int       kThreads      = 512;
constexpr int       kMaxBlocks    = 8192;    // max chunks (partials) per row
constexpr int       kTargetBlocks = 1024;    // chunks per row
constexpr long long kMinChunk     = 2048;

__device__ float2 g_part[2 * kMaxBlocks];    // double buffered {sum, sum-of-squares}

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
// blockIdx.x == 0 : normalize + write chunk blockIdx.y of row `apply_row`
// blockIdx.x == 1 : accumulate statistics of chunk blockIdx.y of row `partial_row`
// A negative row index disables that role for the whole launch (uniform block exit).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(ln_impl::kThreads)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int apply_row, int partial_row, long long cols,
                 long long chunk, int bpr, float eps, int vec) {
    using namespace ln_impl;
    const int bd = blockDim.x;
    const int c  = blockIdx.y;
    __shared__ float shs[32], shq[32];

    if (blockIdx.x == 0) {
        // ---------------- normalize pass ----------------
        if (apply_row < 0) return;

        const float2* pr = ln_impl::g_part + (apply_row & 1) * kMaxBlocks;
        float s = 0.0f, q = 0.0f;
        #pragma unroll 2
        for (int i = threadIdx.x; i < bpr; i += bd) { const float2 t = pr[i]; s += t.x; q += t.y; }
        block_reduce2(s, q, shs, shq);

        const float* bin = input  + (size_t)apply_row * (size_t)cols;
        float*       bou = output + (size_t)apply_row * (size_t)cols;
        const float off = bin[0];

        const float inv_n = 1.0f / (float)cols;
        const float my    = s * inv_n;              // E[y]
        const float mean  = off + my;               // E[x]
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
            #pragma unroll 4
            for (long long i = threadIdx.x; i < n4; i += bd) {
                const float4 x = __ldcg(pi + i);    // L2-resident: L1 would be useless
                const float4 w = pw[i];
                const float4 b = pb[i];
                float4 y;
                y.x = (x.x - mean) * rstd * w.x + b.x;
                y.y = (x.y - mean) * rstd * w.y + b.y;
                y.z = (x.z - mean) * rstd * w.z + b.z;
                y.w = (x.w - mean) * rstd * w.w + b.w;
                __stcs(po + i, y);                  // streaming store: keep L2 for reuse
            }
        } else {
            for (long long i = start + threadIdx.x; i < end; i += bd) {
                const float x = bin[i];
                __stcs(bou + i, (x - mean) * rstd * weight[i] + bias[i]);
            }
        }
    } else {
        // ---------------- statistics pass ----------------
        if (partial_row < 0) return;
        const long long start = (long long)c * chunk;
        long long end = start + chunk;
        if (end > cols) end = cols;

        const float* base = input + (size_t)partial_row * (size_t)cols;
        const float off = base[0];                  // row-uniform offset (numerics)
        float s = 0.0f, q = 0.0f;

        if (vec) {
            const long long n4 = (end - start) >> 2;
            const float4* p = reinterpret_cast<const float4*>(base + start);
            #pragma unroll 4
            for (long long i = threadIdx.x; i < n4; i += bd) {
                const float4 v = __ldcg(p + i);     // pure stream: keep it in L2 for pass 2
                const float a = v.x - off, b = v.y - off, cc2 = v.z - off, d = v.w - off;
                s += (a + b) + (cc2 + d);
                q += (a * a + b * b) + (cc2 * cc2 + d * d);
            }
        } else {
            for (long long i = start + threadIdx.x; i < end; i += bd) {
                const float a = base[i] - off;
                s += a;
                q += a * a;
            }
        }

        block_reduce2(s, q, shs, shq);
        if (threadIdx.x == 0)
            ln_impl::g_part[(partial_row & 1) * kMaxBlocks + c] = make_float2(s, q);
    }
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    using namespace ln_impl;
    if (rows <= 0 || cols <= 0) return;

    const int vec = (cols % 4 == 0) ? 1 : 0;

    long long chunk = (cols + kTargetBlocks - 1) / kTargetBlocks;
    if (chunk < kMinChunk) chunk = (cols < kMinChunk) ? cols : kMinChunk;
    if (vec) chunk = (chunk + 3) & ~3LL;
    int bpr = (int)((cols + chunk - 1) / chunk);
    while (bpr > kMaxBlocks) {
        chunk <<= 1;
        if (vec) chunk = (chunk + 3) & ~3LL;
        bpr = (int)((cols + chunk - 1) / chunk);
    }

    const dim3 grid(2u, (unsigned)bpr);
    // Pipelined: launch r normalizes row r-1 and accumulates row r.
    for (int r = 0; r < rows; ++r)
        layernorm_kernel<<<grid, kThreads, 0, stream>>>(input, weight, bias, output,
                                                        r - 1, r, cols, chunk, bpr, eps, vec);
    layernorm_kernel<<<grid, kThreads, 0, stream>>>(input, weight, bias, output,
                                                    rows - 1, -1, cols, chunk, bpr, eps, vec);
}
