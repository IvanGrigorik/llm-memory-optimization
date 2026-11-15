#pragma once
#include <cuda_runtime.h>
#include <cmath>

// Single-pass layernorm for big rows: the whole GPU cooperatively loads ONE row into
// registers (16 MB fits in the 37 MB register file), a software grid barrier publishes
// the row sum / sum-of-squares, then every thread normalizes from its registers.
// All compulsory traffic only: input read once (ld.cs), output written once (st.cs),
// weight+bias retained in L2. Reduction is float on the warp path, double only for the
// two per-block atomics. One 1024-thread block per SM; grid trimmed to 128 blocks so
// 128*1024*8 float4 = 2^20 exactly (perfect work balance).
// Each thread prefetches its next-row vector into L2 just before the barrier spins so
// DRAM keeps streaming through the barrier's idle window (17 barriers per launch).

#define LN_THREADS       256
#define LN_BPR_MAX       128
#define LN_MAX_ROWS      1024
#define LN_BLOCKS_PER_SM 6

#define LN_FT   1024    // threads per block, single-pass kernel (1 block per SM)
#define LN_FBPS 1       // blocks per SM (guaranteed resident -> barrier is safe)
#define LN_K    8       // float4 per thread held in registers
#define LN_NW   (LN_FT / 32)

__device__ double g_partials[LN_MAX_ROWS * LN_BPR_MAX * 2];
__device__ double g_acc[2 * LN_MAX_ROWS];
__device__ unsigned int g_arrive = 0;
__device__ unsigned int g_gen = 0;

__device__ __forceinline__ void ln_warp_reduce2(double& a, double& b) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, off);
        b += __shfl_down_sync(0xffffffffu, b, off);
    }
}

__device__ __forceinline__ void ln_prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

__device__ __forceinline__ void ln_grid_barrier(unsigned int nblocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int gen = *(volatile unsigned int*)&g_gen;
        __threadfence();
        if (atomicAdd(&g_arrive, 1u) == nblocks - 1) {
            g_arrive = 0;
            __threadfence();
            atomicAdd(&g_gen, 1u);
        } else {
            while (*(volatile unsigned int*)&g_gen == gen) __nanosleep(96);
        }
    }
    __syncthreads();
}

// ------------------------------------------------------- single-pass kernel
__global__ __launch_bounds__(LN_FT, LN_FBPS)
void layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                      const float* __restrict__ bias, float* __restrict__ output,
                      int rows, long long cols, float eps) {
    const unsigned int nb = gridDim.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const long long gtid = (long long)blockIdx.x * LN_FT + tid;
    const long long nthreads = (long long)nb * LN_FT;
    const long long nvec = cols >> 2;

    __shared__ float sh1[LN_NW], sh2[LN_NW];
    __shared__ float s_ms, s_rstd;

    const float4* __restrict__ pin = reinterpret_cast<const float4*>(input);
    const float4* __restrict__ pw  = reinterpret_cast<const float4*>(weight);
    const float4* __restrict__ pb  = reinterpret_cast<const float4*>(bias);
    float4* __restrict__ pout = reinterpret_cast<float4*>(output);

    if (blockIdx.x == 0 && tid == 0) {
        for (int i = 0; i < 2 * rows; ++i) g_acc[i] = 0.0;
    }
    // warm row 0 while the initial barrier spins
    if (gtid < nvec) ln_prefetch_l2(pin + gtid);
    ln_grid_barrier(nb);

    for (int r = 0; r < rows; ++r) {
        const long long vbase = (long long)r * nvec;
        const float shift = __ldg(input + (long long)r * cols);

        float4 v[LN_K];
        float s1 = 0.0f, s2 = 0.0f;
        long long i = gtid;
#pragma unroll
        for (int k = 0; k < LN_K; ++k, i += nthreads) {
            if (i < nvec) {
                const float4 t = __ldcs(pin + vbase + i);   // stream: never reused
                v[k] = t;
                const float a = t.x - shift, b = t.y - shift, c = t.z - shift, d = t.w - shift;
                s1 += (a + b) + (c + d);
                s2 += a * a + b * b + c * c + d * d;
            } else {
                v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }

        // float warp + block reduction; double only for the 2 per-block atomics
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s1 += __shfl_down_sync(0xffffffffu, s1, off);
            s2 += __shfl_down_sync(0xffffffffu, s2, off);
        }
        if (lane == 0) { sh1[wid] = s1; sh2[wid] = s2; }
        __syncthreads();
        if (tid == 0) {
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int t2 = 0; t2 < LN_NW; ++t2) { a += sh1[t2]; b += sh2[t2]; }
            atomicAdd(&g_acc[2 * r], (double)a);
            atomicAdd(&g_acc[2 * r + 1], (double)b);
        }
        // fill the barrier's DRAM idle window with the next row's first vectors
        if (r + 1 < rows && gtid < nvec) ln_prefetch_l2(pin + vbase + nvec + gtid);
        ln_grid_barrier(nb);

        if (tid == 0) {
            const double inv = 1.0 / (double)cols;
            const double t1 = __ldcg((const double*)&g_acc[2 * r]);
            const double t2 = __ldcg((const double*)&g_acc[2 * r + 1]);
            const double msd = t1 * inv;
            double var = t2 * inv - msd * msd;
            if (var < 0.0) var = 0.0;
            s_ms = (float)msd;
            s_rstd = (float)(1.0 / sqrt(var + (double)eps));
        }
        __syncthreads();
        const float c0 = -shift - s_ms;
        const float rstd = s_rstd;

        i = gtid;
#pragma unroll
        for (int k = 0; k < LN_K; ++k, i += nthreads) {
            if (i < nvec) {
                const float4 w = __ldg(pw + i);
                const float4 b = __ldg(pb + i);
                float4 o;
                o.x = (v[k].x + c0) * rstd * w.x + b.x;
                o.y = (v[k].y + c0) * rstd * w.y + b.y;
                o.z = (v[k].z + c0) * rstd * w.z + b.z;
                o.w = (v[k].w + c0) * rstd * w.w + b.w;
                __stcs(pout + vbase + i, o);   // streaming store
            }
        }
    }
}

// -------------------------------------------------------- two-pass fallback
__global__ __launch_bounds__(LN_THREADS, LN_BLOCKS_PER_SM)
void layernorm_stats_kernel(const float* __restrict__ input, long long cols) {
    const int row  = blockIdx.y;
    const int b    = blockIdx.x;
    const int nblk = gridDim.x;
    const int tid  = threadIdx.x;
    const long long base = (long long)row * cols;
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

__global__ __launch_bounds__(LN_THREADS, LN_BLOCKS_PER_SM)
void layernorm_norm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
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
            const double t   = a * inv;
            double v = c * inv - t * t;
            if (v < 0.0) v = 0.0;
            s_mean = (float)((double)shift + t);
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

// ------------------------------------------------------ safety fallback (huge rows)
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

    // Fast single-pass path: vectorizable row that fits in the register-resident tile.
    const int fgrid = LN_FBPS * smCount;
    const long long capacity = (long long)fgrid * LN_FT * LN_K * 4;
    if ((cols & 3LL) == 0 && cols <= capacity) {
        const long long nvec = cols >> 2;
        const long long need = (nvec + (long long)LN_FT * LN_K - 1) / ((long long)LN_FT * LN_K);
        const int g = (int)((need < fgrid) ? need : fgrid);
        layernorm_kernel<<<g, LN_FT, 0, stream>>>(input, weight, bias, output, rows, cols, eps);
        return;
    }

    // Two-pass fallback (one full wave of blocks per row).
    const int total = LN_BLOCKS_PER_SM * smCount;
    int bpr = total / rows;
    if (bpr < 1) bpr = 1;
    if (bpr > LN_BPR_MAX) bpr = LN_BPR_MAX;
    const dim3 grid(bpr, rows);
    layernorm_stats_kernel<<<grid, LN_THREADS, 0, stream>>>(input, cols);
    layernorm_norm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, cols, eps, bpr);
}
