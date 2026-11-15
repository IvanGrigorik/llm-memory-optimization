// LayerNorm over the last 3 dims, rewritten as two fully parallel passes over
// (row, column-chunk) tiles instead of one tiny 16-block grid.
//   pass 1: ln_partial_kernel -> per-block sum and sum-of-squares partials (one read of x)
//   pass 2: layernorm_kernel  -> each block redundantly reduces its row's partials,
//                               then normalizes/applies weight+bias for its chunk.
// float4 vectorized when cols % 4 == 0, scalar otherwise (odd sizes / tails safe).
#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace ln_impl {
constexpr int      kThreads     = 512;
constexpr long long kTargetChunk = 16384;   // columns per block
constexpr int      kMaxBlocks   = 16384;    // partial-scratch capacity

__device__ float g_part_sum[kMaxBlocks];
__device__ float g_part_sumsq[kMaxBlocks];

// Block-wide reduction of (s, q); result broadcast to all threads.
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
// Pass 1: partial sum / sum-of-squares for one (row, chunk) tile.
// blockIdx = chunk * nrows + local_row  -> consecutive blocks cover the same
// column range of different rows (keeps weight/bias hot in L2 in pass 2).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(ln_impl::kThreads)
ln_partial_kernel(const float* __restrict__ input, int row0, int nrows, long long cols,
                  long long chunk, int bpr, int vec) {
    using namespace ln_impl;
    const int bid   = blockIdx.x;
    const int lrow  = bid % nrows;
    const int c     = bid / nrows;
    const int row   = row0 + lrow;

    const long long start = (long long)c * chunk;
    long long end = start + chunk;
    if (end > cols) end = cols;

    const float* base = input + (size_t)row * (size_t)cols;
    float s = 0.0f, q = 0.0f;

    if (vec) {
        const long long n4 = (end - start) >> 2;
        const float4* p = reinterpret_cast<const float4*>(base + start);
        #pragma unroll 4
        for (long long i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = p[i];
            s += (v.x + v.y) + (v.z + v.w);
            q += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    } else {
        for (long long i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float v = base[i];
            s += v;
            q += v * v;
        }
    }

    __shared__ float shs[32], shq[32];
    block_reduce2(s, q, shs, shq);
    if (threadIdx.x == 0) {
        g_part_sum[lrow * bpr + c]   = s;
        g_part_sumsq[lrow * bpr + c] = q;
    }
}

// ---------------------------------------------------------------------------
// Pass 2: finish the row statistics and write the normalized tile.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(ln_impl::kThreads)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols,
                 long long chunk, int bpr, float eps, int vec) {
    using namespace ln_impl;
    const int bid  = blockIdx.x;
    const int lrow = bid % nrows;
    const int c    = bid / nrows;
    const int row  = row0 + lrow;

    // Redundant-but-tiny reduction of the per-chunk partials for this row.
    const float* ps = ln_impl::g_part_sum   + lrow * bpr;
    const float* pq = ln_impl::g_part_sumsq + lrow * bpr;
    float s = 0.0f, q = 0.0f;
    for (int i = threadIdx.x; i < bpr; i += blockDim.x) { s += ps[i]; q += pq[i]; }
    __shared__ float shs[32], shq[32];
    block_reduce2(s, q, shs, shq);

    const float inv_n = 1.0f / (float)cols;
    const float mean  = s * inv_n;
    float var = q * inv_n - mean * mean;
    if (var < 0.0f) var = 0.0f;
    const float rstd = rsqrtf(var + eps);

    const long long start = (long long)c * chunk;
    long long end = start + chunk;
    if (end > cols) end = cols;

    const float* bin = input  + (size_t)row * (size_t)cols;
    float*       bou = output + (size_t)row * (size_t)cols;

    if (vec) {
        const long long n4 = (end - start) >> 2;
        const float4* pi = reinterpret_cast<const float4*>(bin + start);
        const float4* pw = reinterpret_cast<const float4*>(weight + start);
        const float4* pb = reinterpret_cast<const float4*>(bias + start);
        float4*       po = reinterpret_cast<float4*>(bou + start);
        #pragma unroll 4
        for (long long i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 x = pi[i];
            const float4 w = pw[i];
            const float4 b = pb[i];
            float4 y;
            y.x = (x.x - mean) * rstd * w.x + b.x;
            y.y = (x.y - mean) * rstd * w.y + b.y;
            y.z = (x.z - mean) * rstd * w.z + b.z;
            y.w = (x.w - mean) * rstd * w.w + b.w;
            po[i] = y;
        }
    } else {
        for (long long i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float x = bin[i];
            bou[i] = (x - mean) * rstd * weight[i] + bias[i];
        }
    }
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    using namespace ln_impl;
    if (rows <= 0 || cols <= 0) return;

    const int vec = (cols % 4 == 0) ? 1 : 0;
    long long chunk = (cols < kTargetChunk) ? cols : kTargetChunk;
    if (vec) chunk = (chunk + 3) & ~3LL;
    int bpr = (int)((cols + chunk - 1) / chunk);
    while ((long long)rows * (long long)bpr > kMaxBlocks) {
        chunk <<= 1;
        if (vec) chunk = (chunk + 3) & ~3LL;
        bpr = (int)((cols + chunk - 1) / chunk);
    }

    const int grid = rows * bpr;
    ln_partial_kernel<<<grid, kThreads, 0, stream>>>(input, 0, rows, cols, chunk, bpr, vec);
    layernorm_kernel<<<grid, kThreads, 0, stream>>>(input, weight, bias, output,
                                                    0, rows, cols, chunk, bpr, eps, vec);
}
