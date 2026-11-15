// KernelBench L1 #40: LayerNorm over the last three dims, 16 rows x 4194304 floats.
// Round 1: each row is split across many blocks (the seed used one block per row),
// all global traffic is float4 vectorized, and row sums use a hierarchical reduction
// (shared tree -> one atomicAdd per block per row). The normalize kernel loads
// weight/bias once per column chunk and reuses them for every row (rows in inner loop).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int LN_THREADS = 256;
constexpr int LN_MAX_CHUNKS = 1024;
constexpr int LN_ROWS = 512;

// Per-row (sum, sumsq) accumulators, zeroed before every reduce launch.
__device__ double g_stats[2 * LN_ROWS];

__device__ __forceinline__ void ln_block_reduce_add(float fs, float fq, double* dst,
                                                    int tid, double* sh) {
    sh[2 * tid] = (double)fs;
    sh[2 * tid + 1] = (double)fq;
    __syncthreads();
    for (int stride = LN_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh[2 * tid] += sh[2 * (tid + stride)];
            sh[2 * tid + 1] += sh[2 * (tid + stride) + 1];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(dst, sh[0]);
        atomicAdd(dst + 1, sh[1]);
    }
    __syncthreads();
}

// Pass 1: partial sum / sum-of-squares per (block chunk, row), float4 loads.
__global__ void layernorm_partial_kernel(const float* __restrict__ input, int row0, int nrows,
                                         long long cols, long long nvec, int chunks,
                                         double* __restrict__ stats) {
    __shared__ double sh[2 * LN_THREADS];
    const int tid = threadIdx.x;
    const int chunk = blockIdx.x;
    const float* base = input + (long long)row0 * cols;

    long long v0 = 0, v1 = 0, e0 = 0, e1 = 0;
    if (nvec > 0) {
        v0 = nvec * chunk / chunks;
        v1 = nvec * (chunk + 1) / chunks;
    } else {
        e0 = cols * chunk / chunks;
        e1 = cols * (chunk + 1) / chunks;
    }

    for (int r = 0; r < nrows; ++r) {
        const float* row = base + (long long)r * cols;
        float s = 0.0f, q = 0.0f;
        if (nvec > 0) {
            const float4* p = reinterpret_cast<const float4*>(row);
            #pragma unroll 4
            for (long long v = v0 + tid; v < v1; v += LN_THREADS) {
                const float4 x = p[v];
                s += (x.x + x.y) + (x.z + x.w);
                q += (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
            }
            if (chunk == chunks - 1) {
                for (long long c = 4 * nvec + tid; c < cols; c += LN_THREADS) {
                    const float x = row[c];
                    s += x;
                    q += x * x;
                }
            }
        } else {
            for (long long c = e0 + tid; c < e1; c += LN_THREADS) {
                const float x = row[c];
                s += x;
                q += x * x;
            }
        }
        ln_block_reduce_add(s, q, stats + 2 * r, tid, sh);
    }
}

// Pass 2: normalize with float4 loads/stores; weight and bias are hoisted per chunk.
__global__ void layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                                 const float* __restrict__ bias, float* __restrict__ output,
                                 int row0, int nrows, long long cols, float eps,
                                 long long nvec, int chunks, const double* __restrict__ stats) {
    __shared__ float s_mean[LN_ROWS];
    __shared__ float s_inv[LN_ROWS];
    const int tid = threadIdx.x;
    const int chunk = blockIdx.x;
    const long long rbase = (long long)row0 * cols;

    for (int r = tid; r < nrows; r += LN_THREADS) {
        const double s = stats[2 * r];
        const double q = stats[2 * r + 1];
        const double mean = s / (double)cols;
        double var = q / (double)cols - mean * mean;
        if (var < 0.0) var = 0.0;
        s_mean[r] = (float)mean;
        s_inv[r] = rsqrtf((float)var + eps);
    }
    __syncthreads();

    if (nvec > 0) {
        const long long v0 = nvec * chunk / chunks;
        const long long v1 = nvec * (chunk + 1) / chunks;
        const float4* ip = reinterpret_cast<const float4*>(input + rbase);
        float4* op = reinterpret_cast<float4*>(output + rbase);
        const float4* wp = reinterpret_cast<const float4*>(weight);
        const float4* bp = reinterpret_cast<const float4*>(bias);
        for (long long v = v0 + tid; v < v1; v += LN_THREADS) {
            const float4 w = wp[v];
            const float4 b = bp[v];
            #pragma unroll 4
            for (int r = 0; r < nrows; ++r) {
                const float m = s_mean[r];
                const float iv = s_inv[r];
                const float4 x = ip[(long long)r * nvec + v];
                float4 y;
                y.x = (x.x - m) * iv * w.x + b.x;
                y.y = (x.y - m) * iv * w.y + b.y;
                y.z = (x.z - m) * iv * w.z + b.z;
                y.w = (x.w - m) * iv * w.w + b.w;
                op[(long long)r * nvec + v] = y;
            }
        }
        if (chunk == chunks - 1) {
            for (int r = 0; r < nrows; ++r) {
                const float m = s_mean[r];
                const float iv = s_inv[r];
                const float* src = input + rbase + (long long)r * cols;
                float* dst = output + rbase + (long long)r * cols;
                for (long long c = 4 * nvec + tid; c < cols; c += LN_THREADS)
                    dst[c] = (src[c] - m) * iv * weight[c] + bias[c];
            }
        }
    } else {
        const long long e0 = cols * chunk / chunks;
        const long long e1 = cols * (chunk + 1) / chunks;
        for (long long c = e0 + tid; c < e1; c += LN_THREADS) {
            const float w = weight[c];
            const float b = bias[c];
            #pragma unroll 4
            for (int r = 0; r < nrows; ++r) {
                const float m = s_mean[r];
                const float iv = s_inv[r];
                output[rbase + (long long)r * cols + c] =
                    (input[rbase + (long long)r * cols + c] - m) * iv * w + b;
            }
        }
    }
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const bool aligned =
        ((((uintptr_t)input | (uintptr_t)output | (uintptr_t)weight | (uintptr_t)bias) & 15u) == 0);
    const long long nvec = (aligned && ((cols & 3) == 0)) ? (cols >> 2) : 0;
    const long long units = (nvec > 0) ? nvec : cols;
    long long want = units / (LN_THREADS * 4);
    if (want < 1) want = 1;
    if (want > LN_MAX_CHUNKS) want = LN_MAX_CHUNKS;
    const int chunks = (int)want;

    for (int r0 = 0; r0 < rows; r0 += LN_ROWS) {
        const int rn = (rows - r0 < LN_ROWS) ? (rows - r0) : LN_ROWS;
        cudaMemsetAsync(g_stats, 0, sizeof(double) * 2 * (size_t)rn, stream);
        layernorm_partial_kernel<<<chunks, LN_THREADS, 0, stream>>>(input, r0, rn, cols, nvec, chunks, g_stats);
        layernorm_kernel<<<chunks, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                           nvec, chunks, g_stats);
    }
}
