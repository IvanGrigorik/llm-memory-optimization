// KernelBench L1 task 40: float32 LayerNorm over the last three dims of a
// 16x64x256x256 tensor (16 rows x 4194304 columns).
// Round 5, built on round 2, two strategies:
//  * Global atomics and cross-block exchange: the per-chunk double2 partial
//    array is gone. Each phase-1 block adds its per-row partial straight into a
//    per-row double accumulator with atomicAdd and bumps a chunk-count ticket;
//    the block that completes the row derives mean/invstd, publishes them as a
//    float2 and resets the accumulator for the next launch. Phase 2 then reads
//    8 B per row instead of block-reducing every partial.
//  * Exposed load latency: tiles are much smaller (2 K columns in phase 1, 1 K
//    in phase 2) and each grid is capped at sm_count*5 blocks, so a launch
//    fills 5 blocks/SM (40 warps) with 4-6 tiles per block instead of 512
//    blocks (3.6/SM, ~29 warps). Wave quantisation loss drops ~11% -> ~4% and
//    the extra warps keep several independent float4 loads in flight.
//  * Numerics unchanged from round 2 (FP32 per float4 promoted to double,
//    double mean/var). Groups hold <= 32 MiB of rows so the phase-2 re-read
//    hits L2, and LN_RPB=2 rows share each weight/bias float4.
//  * Both hot loops use an aligned float4 bulk plus a <=3 element scalar tail,
//    so any column count is covered exactly and no float4 reads/writes past n.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#define LN_THREADS 256
#define LN_WARPS   (LN_THREADS / 32)
#define LN_BPS     5            // target blocks per SM
#define LN_CHUNK1  2048         // phase-1 tile, columns
#define LN_CHUNK2  1024         // phase-2 tile, columns
#define LN_RPB     2            // rows per phase-2 block

// per-row accumulator for the atomic cross-block reduction (32 B, padded)
struct LnRow {
    double   s;
    double   q;
    unsigned cnt;
    unsigned p0;
    unsigned p1;
    unsigned p2;
};

// warp shuffle -> shared -> broadcast; every thread of the block must call it.
__device__ __forceinline__ void ln_reduce(double& s, double& q, double* red) {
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

// one atomic exchange per block: accumulate, then let the last block of the row
// finish the statistics and reset the slot for the next launch.
__device__ __forceinline__ void ln_publish(int row, double s, double q, unsigned nch,
                                           LnRow* __restrict__ acc, float2* __restrict__ stats,
                                           long long chunks, double inv_cols, float eps) {
    if (threadIdx.x != 0) return;
    atomicAdd(&acc[row].s, s);
    atomicAdd(&acc[row].q, q);
    __threadfence();
    const unsigned old = atomicAdd(&acc[row].cnt, nch);
    if (old + nch != (unsigned)chunks) return;
    const double S = atomicAdd(&acc[row].s, 0.0);
    const double Q = atomicAdd(&acc[row].q, 0.0);
    const double m = S * inv_cols;
    double v = Q * inv_cols - m * m;
    if (v < 0.0) v = 0.0;
    stats[row] = make_float2((float)m, (float)(1.0 / sqrt(v + (double)eps)));
    acc[row].s = 0.0;
    acc[row].q = 0.0;
    acc[row].cnt = 0u;
}

// ---------------------------------------------------------------- phase 1 ---
// Fine-grained column tiles, contiguous range per block, atomics for the
// cross-block row reduction.
__global__ void __launch_bounds__(LN_THREADS, LN_BPS)
ln_partial(const float* __restrict__ input, LnRow* __restrict__ acc,
           float2* __restrict__ stats, long long cols, int row0, int nrows,
           long long chunks, double inv_cols, float eps) {
    const long long total = chunks * (long long)nrows;
    const long long per = (total + gridDim.x - 1) / gridDim.x;
    long long lo = (long long)blockIdx.x * per;
    if (lo > total) lo = total;
    long long hi = lo + per;
    if (hi > total) hi = total;

    const int t = threadIdx.x;
    __shared__ double red[2 * LN_WARPS];

    double sd0 = 0.0, qd0 = 0.0, sd1 = 0.0, qd1 = 0.0;
    long long cur = -1;
    unsigned nch = 0;

    for (long long idx = lo; idx < hi; ++idx) {
        const long long lr = idx / chunks;
        const long long ch = idx - lr * chunks;
        if (lr != cur) {                       // uniform across the block
            if (cur >= 0) {
                double s = sd0 + sd1, q = qd0 + qd1;
                ln_reduce(s, q, red);
                ln_publish(row0 + (int)cur, s, q, nch, acc, stats, chunks, inv_cols, eps);
                sd0 = qd0 = sd1 = qd1 = 0.0;
                nch = 0;
            }
            cur = lr;
        }

        const long long start = ch * (long long)LN_CHUNK1;
        long long n = cols - start;
        if (n > (long long)LN_CHUNK1) n = (long long)LN_CHUNK1;
        const float* p = input + (long long)(row0 + (int)lr) * cols + start;

        if (((cols & 3LL) == 0LL) && (((uintptr_t)p & 15u) == 0u)) {
            const long long stride = (long long)LN_THREADS * 4;
            const long long n4 = n & ~3LL;
            long long i = (long long)t * 4;
            for (; i + stride < n4; i += 2 * stride) {
                const float4 a = __ldg(reinterpret_cast<const float4*>(p + i));
                const float4 b = __ldg(reinterpret_cast<const float4*>(p + i + stride));
                sd0 += (double)((a.x + a.y) + (a.z + a.w));
                qd0 += (double)((a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w));
                sd1 += (double)((b.x + b.y) + (b.z + b.w));
                qd1 += (double)((b.x * b.x + b.y * b.y) + (b.z * b.z + b.w * b.w));
            }
            for (; i < n4; i += stride) {
                const float4 a = __ldg(reinterpret_cast<const float4*>(p + i));
                sd0 += (double)((a.x + a.y) + (a.z + a.w));
                qd0 += (double)((a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w));
            }
            for (long long j = n4 + t; j < n; j += LN_THREADS) {
                const float x = p[j];
                sd0 += (double)x;
                qd0 += (double)(x * x);
            }
        } else {
            for (long long j = t; j < n; j += LN_THREADS) {
                const float x = p[j];
                sd0 += (double)x;
                qd0 += (double)(x * x);
            }
        }
        nch += 1u;
    }

    if (cur >= 0) {
        double s = sd0 + sd1, q = qd0 + qd1;
        ln_reduce(s, q, red);
        ln_publish(row0 + (int)cur, s, q, nch, acc, stats, chunks, inv_cols, eps);
    }
}

// ---------------------------------------------------------------- phase 2 ---
// Small column tiles, LN_RPB rows per block so each weight/bias float4 feeds
// two rows; statistics come from the published float2 table.
__global__ void __launch_bounds__(LN_THREADS, LN_BPS)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 const float2* __restrict__ stats, long long cols,
                 int row0, int nrows, int rpb, long long tiles) {
    const int nrb = (nrows + rpb - 1) / rpb;
    const long long total = tiles * (long long)nrb;
    const long long per = (total + gridDim.x - 1) / gridDim.x;
    long long lo = (long long)blockIdx.x * per;
    if (lo > total) lo = total;
    long long hi = lo + per;
    if (hi > total) hi = total;

    const int t = threadIdx.x;
    const long long stride = (long long)LN_THREADS * 4;

    for (long long idx = lo; idx < hi; ++idx) {
        const long long ct = idx / nrb;
        const int rb = (int)(idx - ct * (long long)nrb);
        const int rf = row0 + rb * rpb;
        int rcnt = nrows - rb * rpb;
        if (rcnt > rpb) rcnt = rpb;

        const long long start = ct * (long long)LN_CHUNK2;
        long long n = cols - start;
        if (n > (long long)LN_CHUNK2) n = (long long)LN_CHUNK2;

        const float2 st0 = __ldg(&stats[rf]);
        const float2 st1 = (rcnt > 1) ? __ldg(&stats[rf + 1]) : st0;

        const long long off = (long long)rf * cols + start;
        const float* wp = weight + start;
        const float* bp = bias + start;
        const float* pa = input + off;
        float* oa = output + off;
        const float* pb = (rcnt > 1) ? pa + cols : pa;
        float* ob = (rcnt > 1) ? oa + cols : oa;

        const bool vec = ((cols & 3LL) == 0LL) &&
            ((((uintptr_t)pa | (uintptr_t)oa | (uintptr_t)wp | (uintptr_t)bp) & 15u) == 0u);
        const long long n4 = n & ~3LL;
        long long i = (long long)t * 4;

        if (vec && rcnt > 1) {
            for (; i < n4; i += stride) {
                const float4 w = __ldg(reinterpret_cast<const float4*>(wp + i));
                const float4 c = __ldg(reinterpret_cast<const float4*>(bp + i));
                const float4 a = __ldcs(reinterpret_cast<const float4*>(pa + i));
                const float4 b = __ldcs(reinterpret_cast<const float4*>(pb + i));
                float4 r0, r1;
                r0.x = (a.x - st0.x) * st0.y * w.x + c.x;
                r0.y = (a.y - st0.x) * st0.y * w.y + c.y;
                r0.z = (a.z - st0.x) * st0.y * w.z + c.z;
                r0.w = (a.w - st0.x) * st0.y * w.w + c.w;
                r1.x = (b.x - st1.x) * st1.y * w.x + c.x;
                r1.y = (b.y - st1.x) * st1.y * w.y + c.y;
                r1.z = (b.z - st1.x) * st1.y * w.z + c.z;
                r1.w = (b.w - st1.x) * st1.y * w.w + c.w;
                __stcs(reinterpret_cast<float4*>(oa + i), r0);
                __stcs(reinterpret_cast<float4*>(ob + i), r1);
            }
            for (long long j = n4 + t; j < n; j += LN_THREADS) {
                oa[j] = (pa[j] - st0.x) * st0.y * wp[j] + bp[j];
                ob[j] = (pb[j] - st1.x) * st1.y * wp[j] + bp[j];
            }
        } else if (vec) {
            for (; i < n4; i += stride) {
                const float4 w = __ldg(reinterpret_cast<const float4*>(wp + i));
                const float4 c = __ldg(reinterpret_cast<const float4*>(bp + i));
                const float4 a = __ldcs(reinterpret_cast<const float4*>(pa + i));
                float4 r0;
                r0.x = (a.x - st0.x) * st0.y * w.x + c.x;
                r0.y = (a.y - st0.x) * st0.y * w.y + c.y;
                r0.z = (a.z - st0.x) * st0.y * w.z + c.z;
                r0.w = (a.w - st0.x) * st0.y * w.w + c.w;
                __stcs(reinterpret_cast<float4*>(oa + i), r0);
            }
            for (long long j = n4 + t; j < n; j += LN_THREADS)
                oa[j] = (pa[j] - st0.x) * st0.y * wp[j] + bp[j];
        } else {
            for (long long j = t; j < n; j += LN_THREADS) {
                oa[j] = (pa[j] - st0.x) * st0.y * wp[j] + bp[j];
                if (rcnt > 1) ob[j] = (pb[j] - st1.x) * st1.y * wp[j] + bp[j];
            }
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
    const long long tiles  = (cols + (long long)LN_CHUNK2 - 1) / (long long)LN_CHUNK2;

    // scratch: rows accumulators (zeroed by the publishing block each launch)
    // followed by rows published float2 statistics.
    static unsigned char* buf = nullptr;
    static long long buf_rows = 0;
    const size_t need = (size_t)rows * (sizeof(LnRow) + sizeof(float2));
    if ((long long)rows > buf_rows) {
        if (buf) { cudaFree(buf); buf = nullptr; buf_rows = 0; }
        void* p = nullptr;
        if (cudaMalloc(&p, need) == cudaSuccess && p != nullptr) {
            cudaMemsetAsync(p, 0, need, stream);
            buf = reinterpret_cast<unsigned char*>(p);
            buf_rows = rows;
        }
    }
    if (buf == nullptr) {
        layernorm_row_kernel<<<rows, LN_THREADS, 0, stream>>>(input, weight, bias, output, rows, cols, eps);
        return;
    }

    LnRow* acc = reinterpret_cast<LnRow*>(buf);
    float2* stats = reinterpret_cast<float2*>(buf + (size_t)rows * sizeof(LnRow));

    static long long maxb = 0;
    if (maxb == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.multiProcessorCount > 0)
            maxb = (long long)prop.multiProcessorCount * LN_BPS;
        else
            maxb = 142 * LN_BPS;
    }

    const double inv_cols = 1.0 / (double)cols;

    // A group's rows plus the weight/bias must stay in the 96 MB L2 so the
    // phase-2 re-read of the input is a hit and weight/bias are reused.
    const long long row_bytes = cols * 4;
    long long g = (32LL << 20) / (row_bytes > 0 ? row_bytes : 1);
    if (g < 1) g = 1;
    if (g > (long long)rows) g = (long long)rows;

    for (long long r0 = 0; r0 < (long long)rows; r0 += g) {
        const long long left = (long long)rows - r0;
        const int gn = (int)(left < g ? left : g);

        const long long tot1 = chunks * (long long)gn;
        const unsigned g1 = (unsigned)(tot1 < maxb ? tot1 : maxb);
        ln_partial<<<g1, LN_THREADS, 0, stream>>>(input, acc, stats, cols, (int)r0, gn,
                                                  chunks, inv_cols, eps);

        const int nrb = (gn + LN_RPB - 1) / LN_RPB;
        const long long tot2 = tiles * (long long)nrb;
        const unsigned g2 = (unsigned)(tot2 < maxb ? tot2 : maxb);
        layernorm_kernel<<<g2, LN_THREADS, 0, stream>>>(input, weight, bias, output, stats, cols,
                                                        (int)r0, gn, LN_RPB, tiles);
    }
}
