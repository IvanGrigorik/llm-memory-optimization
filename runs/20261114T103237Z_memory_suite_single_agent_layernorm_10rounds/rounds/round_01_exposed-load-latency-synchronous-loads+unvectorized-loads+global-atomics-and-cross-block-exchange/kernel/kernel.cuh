#pragma once
#include <cuda_runtime.h>
#include <cmath>

// Layernorm over the last dims. Two streaming passes instead of three:
//   1) stats kernel: many blocks per row compute sum / sum-of-squares of (x - shift)
//      with a warp-shuffle -> shared -> per-block partial reduction (no global atomics).
//   2) normalize kernel: each block re-reduces the small partial array for its row,
//      then streams input/weight/bias and writes the output.
// All streaming loops use float4 (512 B per load instruction) with a scalar tail.

#define LN_THREADS      256
#define LN_BPR_MAX      128      // max blocks per row (partial slots)
#define LN_MAX_ROWS     1024
#define LN_BLOCKS_PER_SM 6       // 6 x 256 = 1536 threads/SM (full occupancy)

__device__ double g_partials[LN_MAX_ROWS * LN_BPR_MAX * 2];

__device__ __forceinline__ void ln_warp_reduce2(double& a, double& b) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, off);
        b += __shfl_down_sync(0xffffffffu, b, off);
    }
}

// ---------------------------------------------------------------- stats pass
__global__ __launch_bounds__(LN_THREADS, LN_BLOCKS_PER_SM)
void layernorm_stats_kernel(const float* __restrict__ input, long long cols) {
    const int row  = blockIdx.y;
    const int b    = blockIdx.x;
    const int nblk = gridDim.x;
    const int tid  = threadIdx.x;
    const long long base = (long long)row * cols;
    // Shift by the first element of the row: keeps E[x^2]-E[x]^2 cancellation harmless.
    const float shift = __ldg(input + base);

    float s1 = 0.0f, s2 = 0.0f;
    const long long stride = (long long)nblk * LN_THREADS;
    if (((cols & 3LL) == 0) && ((base & 3LL) == 0)) {
        const float4* p = reinterpret_cast<const float4*>(input + base);
        const long long nvec = cols >> 2;
        for (long long i = (long long)b * LN_THREADS + tid; i < nvec; i += stride) {
            const float4 v = p[i];
            const float a = v.x - shift, c = v.y - shift, d = v.z - shift, e = v.w - shift;
            s1 += (a + c) + (d + e);
            s2 += a * a + c * c + d * d + e * e;
        }
    } else {
        for (long long i = (long long)b * LN_THREADS + tid; i < cols; i += stride) {
            const float a = input[base + i] - shift;
            s1 += a;
            s2 += a * a;
        }
    }

    double d1 = (double)s1, d2 = (double)s2;
    ln_warp_reduce2(d1, d2);
    __shared__ double sh1[LN_THREADS / 32], sh2[LN_THREADS / 32];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sh1[wid] = d1; sh2[wid] = d2; }
    __syncthreads();
    if (wid == 0) {
        const int nw = LN_THREADS / 32;
        d1 = (lane < nw) ? sh1[lane] : 0.0;
        d2 = (lane < nw) ? sh2[lane] : 0.0;
        ln_warp_reduce2(d1, d2);
        if (lane == 0) {
            const long long idx = ((long long)row * LN_BPR_MAX + b) * 2;
            g_partials[idx]     = d1;
            g_partials[idx + 1] = d2;
        }
    }
}

// ------------------------------------------------------------ normalize pass
__global__ __launch_bounds__(LN_THREADS, LN_BLOCKS_PER_SM)
void layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                      const float* __restrict__ bias, float* __restrict__ output,
                      long long cols, float eps, int nparts) {
    const int row  = blockIdx.y;
    const int b    = blockIdx.x;
    const int nblk = gridDim.x;
    const int tid  = threadIdx.x;
    const long long base = (long long)row * cols;
    const float shift = __ldg(input + base);

    __shared__ double sh1[LN_BPR_MAX], sh2[LN_BPR_MAX];
    __shared__ float s_mean, s_rstd;

    for (int i = tid; i < nparts; i += LN_THREADS) {
        const long long idx = ((long long)row * LN_BPR_MAX + i) * 2;
        sh1[i] = g_partials[idx];
        sh2[i] = g_partials[idx + 1];
    }
    __syncthreads();
    if (tid < 32) {
        double a = 0.0, c = 0.0;
        for (int i = tid; i < nparts; i += 32) { a += sh1[i]; c += sh2[i]; }
        ln_warp_reduce2(a, c);
        if (tid == 0) {
            const double inv = 1.0 / (double)cols;
            const double m   = (double)shift + a * inv;
            const double t   = a * inv;
            double v = c * inv - t * t;
            if (v < 0.0) v = 0.0;
            s_mean = (float)m;
            s_rstd = (float)(1.0 / sqrt(v + (double)eps));
        }
    }
    __syncthreads();
    const float mean = s_mean, rstd = s_rstd;

    const long long stride = (long long)nblk * LN_THREADS;
    if (((cols & 3LL) == 0) && ((base & 3LL) == 0)) {
        const float4* pin  = reinterpret_cast<const float4*>(input + base);
        const float4* pw   = reinterpret_cast<const float4*>(weight);
        const float4* pb   = reinterpret_cast<const float4*>(bias);
        float4*       pout = reinterpret_cast<float4*>(output + base);
        const long long nvec = cols >> 2;
        for (long long i = (long long)b * LN_THREADS + tid; i < nvec; i += stride) {
            const float4 v = pin[i];
            const float4 w = __ldg(pw + i);
            const float4 c = __ldg(pb + i);
            float4 r;
            r.x = (v.x - mean) * rstd * w.x + c.x;
            r.y = (v.y - mean) * rstd * w.y + c.y;
            r.z = (v.z - mean) * rstd * w.z + c.z;
            r.w = (v.w - mean) * rstd * w.w + c.w;
            pout[i] = r;
        }
    } else {
        for (long long i = (long long)b * LN_THREADS + tid; i < cols; i += stride)
            output[base + i] = (input[base + i] - mean) * rstd * weight[i] + bias[i];
    }
}

// --------------------------------------------------- safety fallback (rows > LN_MAX_ROWS)
__global__ void layernorm_fallback_kernel(const float* input, const float* weight, const float* bias,
                                          float* output, int rows, long long cols, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const size_t base = size_t(row) * size_t(cols);
    __shared__ float scratch[256];
    float sum = 0.0f;
    for (long long col = lane; col < cols; col += blockDim.x) sum += input[base + col];
    scratch[lane] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (lane < s) scratch[lane] += scratch[lane + s];
        __syncthreads();
    }
    const float mean = scratch[0] / float(cols);
    __syncthreads();
    float sq = 0.0f;
    for (long long col = lane; col < cols; col += blockDim.x) {
        const float c = input[base + col] - mean;
        sq += c * c;
    }
    scratch[lane] = sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (lane < s) scratch[lane] += scratch[lane + s];
        __syncthreads();
    }
    const float rstd = 1.0f / sqrtf(scratch[0] / float(cols) + eps);
    for (long long col = lane; col < cols; col += blockDim.x)
        output[base + col] = (input[base + col] - mean) * rstd * weight[col] + bias[col];
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    if (rows > LN_MAX_ROWS) {
        layernorm_fallback_kernel<<<rows, 256, 0, stream>>>(input, weight, bias, output, rows, cols, eps);
        return;
    }
    static int smCount = 0;
    if (smCount == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
        if (smCount <= 0) smCount = 142;
    }
    const int total = LN_BLOCKS_PER_SM * smCount;   // one full wave
    int bpr = total / rows;
    if (bpr < 1) bpr = 1;
    if (bpr > LN_BPR_MAX) bpr = LN_BPR_MAX;
    const dim3 grid(bpr, rows);
    layernorm_stats_kernel<<<grid, LN_THREADS, 0, stream>>>(input, cols);
    layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, cols, eps, bpr);
}
