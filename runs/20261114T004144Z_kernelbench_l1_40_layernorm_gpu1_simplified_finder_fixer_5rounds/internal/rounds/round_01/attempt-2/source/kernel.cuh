// KernelBench L1 task 40: float32 LayerNorm over the last three dims of a
// 16x64x256x256 tensor (16 rows x 4194304 columns).
// Round 1 changes:
//  * every row is split across many 256-thread blocks (16 K-element column
//    chunks) so all 142 SMs stream instead of only 16 blocks -> the exposed
//    load latency of the one-block-per-row baseline is removed;
//  * 16 B float4 loads/stores, 4 independent accumulators, #pragma unroll;
//  * hierarchical cross-block exchange: warp shuffle -> shared -> one double
//    atomicAdd per block into per-row sum / sum-of-squares;
//  * phase 2 (layernorm_kernel) streams the row once more and applies the
//    affine transform; weight/bias are reused across rows through L2.
// Fix vs previous attempt: statistics are now interleaved (sum at 2*row,
// sum-of-squares at 2*row+1) so the single memset of 2*rows doubles really
// clears both, instead of leaving the sum-of-squares slots stale across calls.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#define LN_THREADS  256
#define LN_CHUNK    16384
#define LN_MAX_ROWS 16384
#define LN_WARPS    (LN_THREADS / 32)

// Scratch for the cross-block statistics: {sum, sumsq} interleaved per row,
// zeroed with one memset before every launch.
__device__ double g_ln_stats[2 * LN_MAX_ROWS];

// ---------------------------------------------------------------- phase 1 ---
// Partial sum and sum-of-squares over one 16 K column chunk of one row.
// Blocks are numbered row-fastest so concurrently running blocks cover all
// rows of the same column chunk (weight/bias stay hot in L2).
__global__ void __launch_bounds__(LN_THREADS, 5)
ln_partial(const float* __restrict__ input, double* __restrict__ stats,
           int rows, long long cols) {
    const long long c = (long long)blockIdx.x;
    const int row = (int)(c % (long long)rows);
    const long long chunk_idx = c / (long long)rows;
    const long long start = chunk_idx * (long long)LN_CHUNK;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK) n = (long long)LN_CHUNK;

    const float* p = input + (long long)row * cols + start;
    const int t = threadIdx.x;

    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;

    // Head: elements before the first 16 B aligned address.
    long long head = (long long)(((16u - ((unsigned)(uintptr_t)p & 15u)) & 15u) >> 2);
    if (head > n) head = n;
    if ((long long)t < head) { const float v = p[t]; s0 += v; q0 = fmaf(v, v, q0); }

    const float* pv = p + head;
    const long long nv = n - head;
    const long long nvec = nv & ~3LL;
    const long long stride = (long long)LN_THREADS * 4;
    long long i = (long long)t * 4;
#pragma unroll 4
    for (; i < nvec; i += stride) {
        const float4 v = __ldcs(reinterpret_cast<const float4*>(pv + i));
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        q0 = fmaf(v.x, v.x, q0);
        q1 = fmaf(v.y, v.y, q1);
        q2 = fmaf(v.z, v.z, q2);
        q3 = fmaf(v.w, v.w, q3);
    }
    // Tail: at most three leftover elements.
    if ((long long)t < nv - nvec) {
        const float v = pv[nvec + t];
        s0 += v; q0 = fmaf(v, v, q0);
    }

    float s = (s0 + s1) + (s2 + s3);
    float q = (q0 + q1) + (q2 + q3);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    __shared__ float sh_s[LN_WARPS], sh_q[LN_WARPS];
    const int lane = t & 31, warp = t >> 5;
    if (lane == 0) { sh_s[warp] = s; sh_q[warp] = q; }
    __syncthreads();
    if (warp == 0) {
        s = (lane < LN_WARPS) ? sh_s[lane] : 0.f;
        q = (lane < LN_WARPS) ? sh_q[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
            q += __shfl_down_sync(0xffffffffu, q, off);
        }
        if (lane == 0) {
            atomicAdd(&stats[2 * row], (double)s);
            atomicAdd(&stats[2 * row + 1], (double)q);
        }
    }
}

// ---------------------------------------------------------------- phase 2 ---
// Main kernel: stream the chunk again and write (x - mean) * invstd * w + b.
__global__ void __launch_bounds__(LN_THREADS, 5)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int rows, long long cols, float eps, const double* __restrict__ stats) {
    const long long c = (long long)blockIdx.x;
    const int row = (int)(c % (long long)rows);
    const long long chunk_idx = c / (long long)rows;
    const long long start = chunk_idx * (long long)LN_CHUNK;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK) n = (long long)LN_CHUNK;

    const double inv_cols = 1.0 / (double)cols;
    const double mean_d = stats[2 * row] * inv_cols;
    double var_d = stats[2 * row + 1] * inv_cols - mean_d * mean_d;
    if (var_d < 0.0) var_d = 0.0;
    const float mean = (float)mean_d;
    const float invstd = (float)(1.0 / sqrt(var_d + (double)eps));

    const long long off = (long long)row * cols + start;
    const float* p = input + off;
    float* o = output + off;
    const float* w = weight + start;
    const float* b = bias + start;
    const int t = threadIdx.x;

    if ((((uintptr_t)p | (uintptr_t)o | (uintptr_t)w | (uintptr_t)b) & 15u) == 0u) {
        const long long nvec = n & ~3LL;
        const long long stride = (long long)LN_THREADS * 4;
        long long i = (long long)t * 4;
#pragma unroll 4
        for (; i < nvec; i += stride) {
            const float4 v = __ldcs(reinterpret_cast<const float4*>(p + i));
            const float4 wv = __ldg(reinterpret_cast<const float4*>(w + i));
            const float4 bv = __ldg(reinterpret_cast<const float4*>(b + i));
            float4 r;
            r.x = (v.x - mean) * invstd * wv.x + bv.x;
            r.y = (v.y - mean) * invstd * wv.y + bv.y;
            r.z = (v.z - mean) * invstd * wv.z + bv.z;
            r.w = (v.w - mean) * invstd * wv.w + bv.w;
            __stcs(reinterpret_cast<float4*>(o + i), r);
        }
        if ((long long)t < n - nvec) {
            const long long j = nvec + t;
            o[j] = (p[j] - mean) * invstd * w[j] + b[j];
        }
    } else {
        for (long long j = t; j < n; j += LN_THREADS)
            o[j] = (p[j] - mean) * invstd * w[j] + b[j];
    }
}

// Fallback for absurd row counts (never used by the benchmark shapes): the
// original one-block-per-row three-pass algorithm, no cross-block exchange.
__global__ void layernorm_row_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                                     const float* __restrict__ bias, float* __restrict__ output,
                                     int rows, long long cols, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const size_t base = size_t(row) * size_t(cols);
    __shared__ float scratch[LN_THREADS];

    float sum = 0.0f;
    for (long long col = lane; col < cols; col += LN_THREADS)
        sum += input[base + col];
    scratch[lane] = sum;
    __syncthreads();
    for (int stride = LN_THREADS / 2; stride; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        __syncthreads();
    }
    const float mean = scratch[0] / float(cols);
    __syncthreads();

    float squares = 0.0f;
    for (long long col = lane; col < cols; col += LN_THREADS) {
        const float centered = input[base + col] - mean;
        squares += centered * centered;
    }
    scratch[lane] = squares;
    __syncthreads();
    for (int stride = LN_THREADS / 2; stride; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        __syncthreads();
    }
    const float inverse_std = 1.0f / sqrtf(scratch[0] / float(cols) + eps);

    for (long long col = lane; col < cols; col += LN_THREADS)
        output[base + col] = (input[base + col] - mean) * inverse_std * weight[col] + bias[col];
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;

    static double* stats = nullptr;
    static bool stats_ok = false;
    if (stats == nullptr) {
        void* sym = nullptr;
        stats_ok = (cudaGetSymbolAddress(&sym, g_ln_stats) == cudaSuccess) && (sym != nullptr);
        stats = reinterpret_cast<double*>(sym);
    }
    if (!stats_ok || rows > LN_MAX_ROWS) {
        layernorm_row_kernel<<<rows, LN_THREADS, 0, stream>>>(input, weight, bias, output, rows, cols, eps);
        return;
    }

    cudaMemsetAsync(stats, 0, sizeof(double) * 2 * (size_t)rows, stream);

    const long long chunks = (cols + (long long)LN_CHUNK - 1) / (long long)LN_CHUNK;
    const long long total = chunks * (long long)rows;
    const unsigned grid = (unsigned)total;

    ln_partial<<<grid, LN_THREADS, 0, stream>>>(input, stats, rows, cols);
    layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, rows, cols, eps, stats);
}
