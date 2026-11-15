// KernelBench L1 task 40: float32 LayerNorm over the last three dims of a
// 16x64x256x256 tensor (16 rows x 4194304 columns).
// Round 4 (built on round 2). Repair: the row statistics are accumulated in
// double again (round 2 numerics) - FP32 accumulation of the sum of squares
// loses the variance to cancellation whenever the data has a mean much larger
// than its standard deviation, which the reference check rejects.
// Strategy changes kept:
//  * Over-wide data types: no per-element FP64 - each float4 is summed in FP32
//    and promoted to double once per group (2 independent accumulator pairs),
//    so the FP64 pipe sees 2 adds per 4 elements instead of per element.
//  * Exposed load latency: phase 1 issues 4 independent float4 __ldg loads
//    before using any of them (unroll 4) at 5 blocks/SM; phase 2 keeps 6 loads
//    in flight (input __ldcs, weight/bias __ldg, 2x unroll, __stcs stores).
//  * Global atomics / cross-block exchange: hierarchical form - warp shuffle ->
//    shared -> one partial write per block; phase 2 reduces its row's partials
//    with the same warp->shared tree. No atomics, no scratch memset.
//  * Missing reuse (round 2): rows run in L2-sized groups (24 MiB budget ->
//    1 row for the canonical shape) so the phase-2 re-read hits the 96 MB L2
//    and weight/bias stay resident; DRAM ~512 MB per call.
//  * Any column count works: the float4 path needs cols%4==0 and 16 B aligned
//    pointers, otherwise a scalar strided loop covers every element.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#define LN_THREADS 256
#define LN_CHUNK   8192
#define LN_WARPS   (LN_THREADS / 32)

// warp shuffle -> shared -> broadcast; every thread of the block must call it.
__device__ __forceinline__ void ln_reduce2(double& s, double& q, double* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    __syncthreads();
    if (lane == 0) { red[2 * warp] = s; red[2 * warp + 1] = q; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double ts = 0.0, tq = 0.0;
        for (int i = 0; i < LN_WARPS; ++i) { ts += red[2 * i]; tq += red[2 * i + 1]; }
        red[0] = ts; red[1] = tq;
    }
    __syncthreads();
    s = red[0];
    q = red[1];
}

// ---------------------------------------------------------------- phase 1 ---
// One block per (row, 8 K column chunk); FP32 group sums promoted per float4,
// four independent float4 loads in flight.
__global__ void __launch_bounds__(LN_THREADS, 5)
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
        for (; i + 3 * stride < n; i += 4 * stride) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(p + i));
            const float4 b = __ldg(reinterpret_cast<const float4*>(p + i + stride));
            const float4 c = __ldg(reinterpret_cast<const float4*>(p + i + 2 * stride));
            const float4 d = __ldg(reinterpret_cast<const float4*>(p + i + 3 * stride));
            sd0 += (double)((a.x + a.y) + (a.z + a.w));
            qd0 += (double)((a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w));
            sd1 += (double)((b.x + b.y) + (b.z + b.w));
            qd1 += (double)((b.x * b.x + b.y * b.y) + (b.z * b.z + b.w * b.w));
            sd0 += (double)((c.x + c.y) + (c.z + c.w));
            qd0 += (double)((c.x * c.x + c.y * c.y) + (c.z * c.z + c.w * c.w));
            sd1 += (double)((d.x + d.y) + (d.z + d.w));
            qd1 += (double)((d.x * d.x + d.y * d.y) + (d.z * d.z + d.w * d.w));
        }
        for (; i < n; i += stride) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(p + i));
            sd0 += (double)((a.x + a.y) + (a.z + a.w));
            qd0 += (double)((a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w));
        }
    } else {
        for (long long i = t; i < n; i += LN_THREADS) {
            const double x = (double)p[i];
            sd0 += x;
            qd0 += x * x;
        }
    }

    double s = sd0 + sd1, q = qd0 + qd1;
    __shared__ double red[2 * LN_WARPS];
    ln_reduce2(s, q, red);
    if (t == 0) part[(long long)row * chunks + ch] = make_double2(s, q);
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

    // ---- hierarchical cross-block reduction of this row's chunk partials ----
    const double2* rowpart = part + (long long)row * chunks;
    double s = 0.0, q = 0.0;
    for (long long k = t; k < chunks; k += LN_THREADS) {
        const double2 v = rowpart[k];
        s += v.x; q += v.y;
    }
    __shared__ double red[2 * LN_WARPS];
    ln_reduce2(s, q, red);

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
        long long i = (long long)t * 4;
        for (; i + stride < n; i += 2 * stride) {
            const float4 a0 = __ldcs(reinterpret_cast<const float4*>(p + i));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(wp + i));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bp + i));
            const float4 a1 = __ldcs(reinterpret_cast<const float4*>(p + i + stride));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(wp + i + stride));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(bp + i + stride));
            float4 r0, r1;
            r0.x = (a0.x - mean) * invstd * w0.x + c0.x;
            r0.y = (a0.y - mean) * invstd * w0.y + c0.y;
            r0.z = (a0.z - mean) * invstd * w0.z + c0.z;
            r0.w = (a0.w - mean) * invstd * w0.w + c0.w;
            r1.x = (a1.x - mean) * invstd * w1.x + c1.x;
            r1.y = (a1.y - mean) * invstd * w1.y + c1.y;
            r1.z = (a1.z - mean) * invstd * w1.z + c1.z;
            r1.w = (a1.w - mean) * invstd * w1.w + c1.w;
            __stcs(reinterpret_cast<float4*>(o + i), r0);
            __stcs(reinterpret_cast<float4*>(o + i + stride), r1);
        }
        for (; i < n; i += stride) {
            const float4 a0 = __ldcs(reinterpret_cast<const float4*>(p + i));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(wp + i));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bp + i));
            float4 r0;
            r0.x = (a0.x - mean) * invstd * w0.x + c0.x;
            r0.y = (a0.y - mean) * invstd * w0.y + c0.y;
            r0.z = (a0.z - mean) * invstd * w0.z + c0.z;
            r0.w = (a0.w - mean) * invstd * w0.w + c0.w;
            __stcs(reinterpret_cast<float4*>(o + i), r0);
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

    // One group's rows plus the 32 MiB of weight+bias must fit in the 96 MB L2,
    // so the phase-2 re-read of the input stays a cache hit.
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