// KernelBench L1 task 40: float32 LayerNorm over the last three dims of a
// 16x64x256x256 tensor (16 rows x 4194304 columns).
// Round 2 changes, two strategies:
//  * Over-wide data types: the phase-1 inner loop no longer does FP64 math per
//    element (Ada issues FP64 at 1/64 of the FP32 rate). Each float4 is summed
//    in FP32 and only the 4-element group is promoted to a double accumulator,
//    so the FP64 pipe stays nearly idle while the row statistics keep ~1e-7
//    relative accuracy. Block/warp reduction stays in double.
//  * Missing reuse: rows are processed in L2-sized groups (one 16 MiB row at a
//    time for the canonical case) so the phase-2 re-read of a row hits the
//    96 MiB L2 instead of DRAM, and the 32 MiB of weight/bias stay resident
//    across groups. DRAM traffic drops from ~836 MB to ~570 MB per call.
//  * Partials are stored as double2 in [row][chunk] order, so the phase-2
//    cross-chunk reduction is a coalesced 16 B read per thread.
//  * Alignment is handled by a whole-chunk scalar strided path, so every element
//    is covered for any column count (including counts not divisible by 4).
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#define LN_THREADS 256
#define LN_CHUNK   8192
#define LN_WARPS   (LN_THREADS / 32)

// ---------------------------------------------------------------- phase 1 ---
// One block per (row, chunk). FP32 group sums promoted to double once per
// float4, two independent accumulator pairs, unrolled float4 loads.
__global__ void __launch_bounds__(LN_THREADS, 4)
ln_partial(const float* __restrict__ input, double2* __restrict__ part,
           int rows, long long cols, int row0, int nrows, long long chunks) {
    const int blk = blockIdx.x;
    const int row = row0 + (blk % nrows);
    const long long ch = (long long)(blk / nrows);
    const long long start = ch * (long long)LN_CHUNK;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK) n = (long long)LN_CHUNK;

    const float* p = input + (long long)row * cols + start;
    const int t = threadIdx.x;

    double sd0 = 0.0, qd0 = 0.0, sd1 = 0.0, qd1 = 0.0;

    if (((cols & 3LL) == 0LL) && (((uintptr_t)p & 15u) == 0u)) {
        const long long stride = (long long)LN_THREADS * 4;
        long long i = (long long)t * 4;
        for (; i + stride < n; i += 2 * stride) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(p + i));
            const float4 c = __ldg(reinterpret_cast<const float4*>(p + i + stride));
            sd0 += (double)((a.x + a.y) + (a.z + a.w));
            qd0 += (double)((a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w));
            sd1 += (double)((c.x + c.y) + (c.z + c.w));
            qd1 += (double)((c.x * c.x + c.y * c.y) + (c.z * c.z + c.w * c.w));
        }
        for (; i < n; i += stride) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(p + i));
            sd0 += (double)((a.x + a.y) + (a.z + a.w));
            qd0 += (double)((a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w));
        }
    } else {
        for (long long i = t; i < n; i += LN_THREADS) {
            const float x = p[i];
            sd0 += (double)x;
            qd0 += (double)(x * x);
        }
    }

    double s = sd0 + sd1;
    double q = qd0 + qd1;

    __shared__ double red[2 * LN_WARPS];
    const int lane = t & 31, warp = t >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    if (lane == 0) { red[2 * warp] = s; red[2 * warp + 1] = q; }
    __syncthreads();
    if (t == 0) {
        double ts = 0.0, tq = 0.0;
        for (int i = 0; i < LN_WARPS; ++i) { ts += red[2 * i]; tq += red[2 * i + 1]; }
        part[(long long)row * chunks + ch] = make_double2(ts, tq);
    }
}

// ---------------------------------------------------------------- phase 2 ---
__global__ void __launch_bounds__(LN_THREADS, 4)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int rows, long long cols, float eps, const double2* __restrict__ part,
                 long long chunks, int row0, int nrows) {
    const int blk = blockIdx.x;
    const int row = row0 + (blk % nrows);
    const long long ch = (long long)(blk / nrows);
    const long long start = ch * (long long)LN_CHUNK;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK) n = (long long)LN_CHUNK;

    const int t = threadIdx.x;

    // ---- block-wide reduction of this row's per-chunk partials (coalesced) ----
    const double2* rowpart = part + (long long)row * chunks;
    double s = 0.0, q = 0.0;
    for (long long k = t; k < chunks; k += LN_THREADS) {
        const double2 v = rowpart[k];
        s += v.x; q += v.y;
    }

    __shared__ double red[2 * LN_WARPS];
    const int lane = t & 31, warp = t >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    if (lane == 0) { red[2 * warp] = s; red[2 * warp + 1] = q; }
    __syncthreads();
    if (t == 0) {
        double ts = 0.0, tq = 0.0;
        for (int i = 0; i < LN_WARPS; ++i) { ts += red[2 * i]; tq += red[2 * i + 1]; }
        red[0] = ts;
        red[1] = tq;
    }
    __syncthreads();

    const double inv_cols = 1.0 / (double)cols;
    const double mean_d = red[0] * inv_cols;
    double var_d = red[1] * inv_cols - mean_d * mean_d;
    if (var_d < 0.0) var_d = 0.0;
    const float mean = (float)mean_d;
    const float invstd = (float)(1.0 / sqrt(var_d + (double)eps));

    // ---- normalise + affine ----
    const long long off = (long long)row * cols + start;
    const float* p = input + off;
    float* o = output + off;
    const float* wp = weight + start;
    const float* bp = bias + start;

    if (((cols & 3LL) == 0LL) &&
        ((((uintptr_t)p | (uintptr_t)o | (uintptr_t)wp | (uintptr_t)bp) & 15u) == 0u)) {
        const long long stride = (long long)LN_THREADS * 4;
        for (long long i = (long long)t * 4; i < n; i += stride) {
            const float4 v = __ldcs(reinterpret_cast<const float4*>(p + i));
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wp + i));
            const float4 bv = __ldg(reinterpret_cast<const float4*>(bp + i));
            float4 r;
            r.x = (v.x - mean) * invstd * wv.x + bv.x;
            r.y = (v.y - mean) * invstd * wv.y + bv.y;
            r.z = (v.z - mean) * invstd * wv.z + bv.z;
            r.w = (v.w - mean) * invstd * wv.w + bv.w;
            __stcs(reinterpret_cast<float4*>(o + i), r);
        }
    } else {
        for (long long i = t; i < n; i += LN_THREADS)
            o[i] = (p[i] - mean) * invstd * wp[i] + bp[i];
    }
}

// Safety net if the scratch allocation fails: original one-block-per-row form.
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

    const long long chunks = (cols + (long long)LN_CHUNK - 1) / (long long)LN_CHUNK;
    const long long total = chunks * (long long)rows;

    static double2* part = nullptr;
    static long long part_capacity = 0;   // in double2 slots
    if (total > part_capacity) {
        if (part) { cudaFree(part); part = nullptr; part_capacity = 0; }
        void* buf = nullptr;
        if (cudaMalloc(&buf, sizeof(double2) * (size_t)total) == cudaSuccess && buf != nullptr) {
            part = reinterpret_cast<double2*>(buf);
            part_capacity = total;
        }
    }
    if (part == nullptr) {
        layernorm_row_kernel<<<rows, LN_THREADS, 0, stream>>>(input, weight, bias, output, rows, cols, eps);
        return;
    }

    // Rows per launch: one group's input must stay in L2 next to the 32 MiB of
    // weight+bias that every group re-reads, so the phase-2 re-read is a hit.
    const long long row_bytes = cols * 4;
    long long g = (24LL << 20) / (row_bytes > 0 ? row_bytes : 1);
    if (g < 1) g = 1;
    if (g > (long long)rows) g = (long long)rows;

    for (long long r0 = 0; r0 < (long long)rows; r0 += g) {
        const long long left = (long long)rows - r0;
        const int gn = (int)(left < g ? left : g);
        const unsigned grid = (unsigned)(chunks * (long long)gn);
        ln_partial<<<grid, LN_THREADS, 0, stream>>>(input, part, rows, cols, (int)r0, gn, chunks);
        layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, rows, cols, eps,
                                                          part, chunks, (int)r0, gn);
    }
}
