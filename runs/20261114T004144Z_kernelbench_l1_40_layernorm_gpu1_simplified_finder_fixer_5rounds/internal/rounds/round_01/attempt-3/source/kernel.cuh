// KernelBench L1 task 40: float32 LayerNorm over the last three dims of a
// 16x64x256x256 tensor (16 rows x 4194304 columns).
// Round 1: two-phase split so all 142 SMs stream the tensor.
//  * phase 1 (ln_partial): each row is cut into 16 K-column chunks, one block
//    per chunk (row-fastest block order so all rows share weight/bias in L2);
//    16 B float4 __ldcs loads, 4 independent accumulators, unroll 4.
//  * hierarchical cross-block exchange: warp shuffle -> shared -> one partial
//    per block written to a unique slot (no atomics, no zeroing, so a launch
//    can never see stale statistics).
//  * phase 2 (layernorm_kernel): reduces this row's partials block-wide, then
//    streams the chunk again with float4 __ldg/__stcs and writes the result.
//  * accumulation is in double, so var = sumsq/N - mean^2 is exact enough for
//    any input range. Non-multiple-of-4 or unaligned column counts take a
//    scalar strided path (no head/tail arithmetic to get wrong).
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#define LN_THREADS 256
#define LN_CHUNK   16384
#define LN_WARPS   (LN_THREADS / 32)

// ---------------------------------------------------------------- phase 1 ---
__global__ void __launch_bounds__(LN_THREADS, 4)
ln_partial(const float* __restrict__ input, double* __restrict__ part,
           int rows, long long cols) {
    const long long c = (long long)blockIdx.x;
    const int row = (int)(c % (long long)rows);
    const long long ch = c / (long long)rows;
    const long long start = ch * (long long)LN_CHUNK;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK) n = (long long)LN_CHUNK;

    const float* p = input + (long long)row * cols + start;
    const int t = threadIdx.x;

    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;

    if (((cols & 3LL) == 0LL) && (((uintptr_t)p & 15u) == 0u)) {
        const long long stride = (long long)LN_THREADS * 4;
        for (long long i = (long long)t * 4; i < n; i += stride) {
            const float4 v = __ldcs(reinterpret_cast<const float4*>(p + i));
            const double x0 = (double)v.x, x1 = (double)v.y;
            const double x2 = (double)v.z, x3 = (double)v.w;
            s0 += x0; s1 += x1; s2 += x2; s3 += x3;
            q0 += x0 * x0; q1 += x1 * x1; q2 += x2 * x2; q3 += x3 * x3;
        }
    } else {
        for (long long i = t; i < n; i += LN_THREADS) {
            const double x = (double)p[i];
            s0 += x;
            q0 += x * x;
        }
    }

    double s = (s0 + s1) + (s2 + s3);
    double q = (q0 + q1) + (q2 + q3);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    __shared__ double red[2 * LN_WARPS];
    const int lane = t & 31, warp = t >> 5;
    if (lane == 0) { red[2 * warp] = s; red[2 * warp + 1] = q; }
    __syncthreads();
    if (t == 0) {
        double ts = 0.0, tq = 0.0;
        for (int i = 0; i < LN_WARPS; ++i) { ts += red[2 * i]; tq += red[2 * i + 1]; }
        const long long slot = 2 * (ch * (long long)rows + row);
        part[slot] = ts;
        part[slot + 1] = tq;
    }
}

// ---------------------------------------------------------------- phase 2 ---
__global__ void __launch_bounds__(LN_THREADS, 4)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int rows, long long cols, float eps, const double* __restrict__ part,
                 long long chunks) {
    const long long c = (long long)blockIdx.x;
    const int row = (int)(c % (long long)rows);
    const long long ch = c / (long long)rows;
    const long long start = ch * (long long)LN_CHUNK;
    long long n = cols - start;
    if (n > (long long)LN_CHUNK) n = (long long)LN_CHUNK;

    const int t = threadIdx.x;

    // ---- block-wide reduction of this row's per-chunk partials ----
    double s = 0.0, q = 0.0;
    for (long long k = (long long)t; k < chunks; k += LN_THREADS) {
        const long long slot = 2 * (k * (long long)rows + row);
        s += part[slot];
        q += part[slot + 1];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        q += __shfl_down_sync(0xffffffffu, q, off);
    }
    __shared__ double red[2 * LN_WARPS];
    const int lane = t & 31, warp = t >> 5;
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
    const float* w = weight + start;
    const float* b = bias + start;

    if (((cols & 3LL) == 0LL) &&
        ((((uintptr_t)p | (uintptr_t)o | (uintptr_t)w | (uintptr_t)b) & 15u) == 0u)) {
        const long long stride = (long long)LN_THREADS * 4;
        for (long long i = (long long)t * 4; i < n; i += stride) {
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
    } else {
        for (long long i = t; i < n; i += LN_THREADS)
            o[i] = (p[i] - mean) * invstd * w[i] + b[i];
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

    static double* part = nullptr;
    static long long part_capacity = 0;   // in doubles
    if (2 * total > part_capacity) {
        if (part) { cudaFree(part); part = nullptr; part_capacity = 0; }
        void* buf = nullptr;
        if (cudaMalloc(&buf, sizeof(double) * 2 * (size_t)total) == cudaSuccess && buf != nullptr) {
            part = reinterpret_cast<double*>(buf);
            part_capacity = 2 * total;
        }
    }
    if (part == nullptr) {
        layernorm_row_kernel<<<rows, LN_THREADS, 0, stream>>>(input, weight, bias, output, rows, cols, eps);
        return;
    }

    const unsigned grid = (unsigned)total;
    ln_partial<<<grid, LN_THREADS, 0, stream>>>(input, part, rows, cols);
    layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, rows, cols, eps, part, chunks);
}
