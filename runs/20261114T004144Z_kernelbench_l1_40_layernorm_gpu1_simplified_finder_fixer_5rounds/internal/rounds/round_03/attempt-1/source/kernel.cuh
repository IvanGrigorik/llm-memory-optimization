// KernelBench L1 task 40: float32 LayerNorm over the last three dims of a
// 16x64x256x256 tensor (16 rows x 4194304 columns).
// Round 3 changes (two strategies):
//  * Exposed load latency: both hot loops are explicitly unrolled so several
//    independent 16 B loads are in flight before the first value is consumed
//    (4 float4 per thread in phase 1, 8 in the two-row phase-2 path), and
//    __launch_bounds__ keeps 4 blocks/SM (32 warps) to hide the rest.
//  * Missing reuse: phase 2 register-blocks LN_RPB=2 rows of the same column
//    tile per block, so every weight/bias float4 is loaded once and applied to
//    two rows -> weight/bias L2 read traffic is halved. Groups are sized so a
//    group's rows plus weight/bias stay inside the 96 MB L2 (2 rows = 32 MiB),
//    keeping the phase-2 re-read of the input an L2 hit.
//  * Phase-1 tile is 16 K columns and phase-2 tile 8 K columns, so the
//    canonical shape needs 8 groups (16 launches) instead of 16 groups (32).
//  * Statistics stay FP32 per float4, promoted to double per group; the
//    block reduction and mean/var are in double. Any column count works: the
//    vector path needs cols%4==0 plus 16 B aligned pointers, otherwise a
//    scalar strided loop covers every element of every row.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#define LN_THREADS 256
#define LN_WARPS   (LN_THREADS / 32)
#define LN_CHUNK1  16384
#define LN_CHUNK2  8192
#define LN_RPB     2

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
// One block per (row, 16 K column chunk); 4 independent float4 loads in flight.
__global__ void __launch_bounds__(LN_THREADS, 4)
ln_partial(const float* __restrict__ input, double2* __restrict__ part,
           int rows, long long cols, int row0, int nrows, long long chunks) {
    const int blk = blockIdx.x;
    const int row = row0 + (blk % nrows);
    const long long ch = (long long)(blk / nrows);
    const long long start = ch * (long long)LN_CHUNK1;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK1) n = (long long)LN_CHUNK1;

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

    double s = sd0 + sd1;
    double q = qd0 + qd1;
    __shared__ double red[2 * LN_WARPS];
    ln_reduce2(s, q, red);
    if (t == 0) part[(long long)row * chunks + ch] = make_double2(s, q);
}

// ---------------------------------------------------------------- phase 2 ---
// One block per (row-block of LN_RPB rows, 8 K column chunk). The weight/bias
// float4 is loaded once per iteration and applied to both rows (register reuse).
__global__ void __launch_bounds__(LN_THREADS, 4)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int rows, long long cols, float eps, const double2* __restrict__ part,
                 long long chunks, int row0, int nrows, int rpb) {
    const int blk = blockIdx.x;
    const int nrb = (nrows + rpb - 1) / rpb;
    const int rb = blk % nrb;
    const long long ch = (long long)(blk / nrb);
    const int rf = row0 + rb * rpb;
    int rcnt = nrows - rb * rpb;
    if (rcnt > rpb) rcnt = rpb;

    const int t = threadIdx.x;
    __shared__ double red[2 * LN_WARPS];
    const double inv_cols = 1.0 / (double)cols;

    // ---- row 0 statistics (block-wide reduction of this row's partials) ----
    const double2* rp0 = part + (long long)rf * chunks;
    double s0 = 0.0, q0 = 0.0;
    for (long long k = t; k < chunks; k += LN_THREADS) {
        const double2 v = rp0[k];
        s0 += v.x; q0 += v.y;
    }
    ln_reduce2(s0, q0, red);
    double m0d = s0 * inv_cols;
    double v0d = q0 * inv_cols - m0d * m0d;
    if (v0d < 0.0) v0d = 0.0;
    const float m0 = (float)m0d;
    const float i0 = (float)(1.0 / sqrt(v0d + (double)eps));

    // ---- optional row 1 statistics ----
    float m1 = 0.0f, i1 = 0.0f;
    if (rcnt > 1) {
        const double2* rp1 = rp0 + chunks;
        double s1 = 0.0, q1 = 0.0;
        for (long long k = t; k < chunks; k += LN_THREADS) {
            const double2 v = rp1[k];
            s1 += v.x; q1 += v.y;
        }
        ln_reduce2(s1, q1, red);
        double m1d = s1 * inv_cols;
        double v1d = q1 * inv_cols - m1d * m1d;
        if (v1d < 0.0) v1d = 0.0;
        m1 = (float)m1d;
        i1 = (float)(1.0 / sqrt(v1d + (double)eps));
    }

    // ---- normalise + affine ----
    const long long start = ch * (long long)LN_CHUNK2;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK2) n = (long long)LN_CHUNK2;

    const long long base = (long long)rf * cols + start;
    const float* wp = weight + start;
    const float* bp = bias + start;
    const float* pa = input + base;
    float* oa = output + base;
    const float* pb = pa + cols;
    float* ob = oa + cols;

    const bool vec = ((cols & 3LL) == 0LL) &&
        ((((uintptr_t)pa | (uintptr_t)oa | (uintptr_t)wp | (uintptr_t)bp) & 15u) == 0u);
    const long long stride = (long long)LN_THREADS * 4;
    const long long t4 = (long long)t * 4;

    if (vec && rcnt > 1) {
        long long i = t4;
        for (; i + stride < n; i += 2 * stride) {
            const float4 a0 = __ldcs(reinterpret_cast<const float4*>(pa + i));
            const float4 b0 = __ldcs(reinterpret_cast<const float4*>(pb + i));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(wp + i));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bp + i));
            const float4 a1 = __ldcs(reinterpret_cast<const float4*>(pa + i + stride));
            const float4 b1 = __ldcs(reinterpret_cast<const float4*>(pb + i + stride));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(wp + i + stride));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(bp + i + stride));
            float4 r0, r1;
            r0.x = (a0.x - m0) * i0 * w0.x + c0.x;
            r0.y = (a0.y - m0) * i0 * w0.y + c0.y;
            r0.z = (a0.z - m0) * i0 * w0.z + c0.z;
            r0.w = (a0.w - m0) * i0 * w0.w + c0.w;
            r1.x = (b0.x - m1) * i1 * w0.x + c0.x;
            r1.y = (b0.y - m1) * i1 * w0.y + c0.y;
            r1.z = (b0.z - m1) * i1 * w0.z + c0.z;
            r1.w = (b0.w - m1) * i1 * w0.w + c0.w;
            __stcs(reinterpret_cast<float4*>(oa + i), r0);
            __stcs(reinterpret_cast<float4*>(ob + i), r1);
            r0.x = (a1.x - m0) * i0 * w1.x + c1.x;
            r0.y = (a1.y - m0) * i0 * w1.y + c1.y;
            r0.z = (a1.z - m0) * i0 * w1.z + c1.z;
            r0.w = (a1.w - m0) * i0 * w1.w + c1.w;
            r1.x = (b1.x - m1) * i1 * w1.x + c1.x;
            r1.y = (b1.y - m1) * i1 * w1.y + c1.y;
            r1.z = (b1.z - m1) * i1 * w1.z + c1.z;
            r1.w = (b1.w - m1) * i1 * w1.w + c1.w;
            __stcs(reinterpret_cast<float4*>(oa + i + stride), r0);
            __stcs(reinterpret_cast<float4*>(ob + i + stride), r1);
        }
        for (; i < n; i += stride) {
            const float4 a0 = __ldcs(reinterpret_cast<const float4*>(pa + i));
            const float4 b0 = __ldcs(reinterpret_cast<const float4*>(pb + i));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(wp + i));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bp + i));
            float4 r0, r1;
            r0.x = (a0.x - m0) * i0 * w0.x + c0.x;
            r0.y = (a0.y - m0) * i0 * w0.y + c0.y;
            r0.z = (a0.z - m0) * i0 * w0.z + c0.z;
            r0.w = (a0.w - m0) * i0 * w0.w + c0.w;
            r1.x = (b0.x - m1) * i1 * w0.x + c0.x;
            r1.y = (b0.y - m1) * i1 * w0.y + c0.y;
            r1.z = (b0.z - m1) * i1 * w0.z + c0.z;
            r1.w = (b0.w - m1) * i1 * w0.w + c0.w;
            __stcs(reinterpret_cast<float4*>(oa + i), r0);
            __stcs(reinterpret_cast<float4*>(ob + i), r1);
        }
    } else if (vec) {
        long long i = t4;
        for (; i + stride < n; i += 2 * stride) {
            const float4 a0 = __ldcs(reinterpret_cast<const float4*>(pa + i));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(wp + i));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bp + i));
            const float4 a1 = __ldcs(reinterpret_cast<const float4*>(pa + i + stride));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(wp + i + stride));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(bp + i + stride));
            float4 r0;
            r0.x = (a0.x - m0) * i0 * w0.x + c0.x;
            r0.y = (a0.y - m0) * i0 * w0.y + c0.y;
            r0.z = (a0.z - m0) * i0 * w0.z + c0.z;
            r0.w = (a0.w - m0) * i0 * w0.w + c0.w;
            __stcs(reinterpret_cast<float4*>(oa + i), r0);
            r0.x = (a1.x - m0) * i0 * w1.x + c1.x;
            r0.y = (a1.y - m0) * i0 * w1.y + c1.y;
            r0.z = (a1.z - m0) * i0 * w1.z + c1.z;
            r0.w = (a1.w - m0) * i0 * w1.w + c1.w;
            __stcs(reinterpret_cast<float4*>(oa + i + stride), r0);
        }
        for (; i < n; i += stride) {
            const float4 a0 = __ldcs(reinterpret_cast<const float4*>(pa + i));
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(wp + i));
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(bp + i));
            float4 r0;
            r0.x = (a0.x - m0) * i0 * w0.x + c0.x;
            r0.y = (a0.y - m0) * i0 * w0.y + c0.y;
            r0.z = (a0.z - m0) * i0 * w0.z + c0.z;
            r0.w = (a0.w - m0) * i0 * w0.w + c0.w;
            __stcs(reinterpret_cast<float4*>(oa + i), r0);
        }
    } else {
        for (long long i = t; i < n; i += LN_THREADS)
            oa[i] = (pa[i] - m0) * i0 * wp[i] + bp[i];
        if (rcnt > 1) {
            for (long long i = t; i < n; i += LN_THREADS)
                ob[i] = (pb[i] - m1) * i1 * wp[i] + bp[i];
        }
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

    const long long chunks = (cols + (long long)LN_CHUNK1 - 1) / (long long)LN_CHUNK1;
    const long long chunks2 = (cols + (long long)LN_CHUNK2 - 1) / (long long)LN_CHUNK2;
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

    // Rows per launch: a group's rows plus the 32 MiB of weight+bias must fit in
    // the 96 MB L2, so the phase-2 re-read of the input stays a hit.
    const long long row_bytes = cols * 4;
    long long g = (32LL << 20) / (row_bytes > 0 ? row_bytes : 1);
    if (g < 1) g = 1;
    if (g > (long long)rows) g = (long long)rows;

    for (long long r0 = 0; r0 < (long long)rows; r0 += g) {
        const long long left = (long long)rows - r0;
        const int gn = (int)(left < g ? left : g);
        const int nrb = (gn + LN_RPB - 1) / LN_RPB;
        ln_partial<<<(unsigned)(chunks * (long long)gn), LN_THREADS, 0, stream>>>(
            input, part, rows, cols, (int)r0, gn, chunks);
        layernorm_kernel<<<(unsigned)(chunks2 * (long long)nrb), LN_THREADS, 0, stream>>>(
            input, weight, bias, output, rows, cols, eps, part, chunks, (int)r0, gn, LN_RPB);
    }
}
