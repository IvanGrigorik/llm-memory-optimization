// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Round 4 rewrite of round 3.
// Missing reuse: rows are processed in groups (input + weight/bias fit in the 96 MB L2) so the
// normalize pass re-reads its input from L2, and the normalize pass now fuses all rows of the
// group into one block per column chunk, so each weight/bias float4 is loaded once per group and
// reused across the group's rows (25% fewer memory instructions and less L2 traffic). Output uses
// __stcs and the pass-2 input __ldcs so neither evicts weight/bias. Exposed load latency: 32
// warps/SM (4 blocks/SM) instead of 16, 8 independent float4 loads per iteration in the stats pass
// with an 8/4/2/1 cascade, 4 independent loads per row in the normalize pass, and both grids are
// sized to one full wave so there is no tail imbalance. Pass-1 and pass-2 chunk counts are chosen
// independently so both launches fill the machine.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int LN_THREADS = 256;
constexpr int LN_WARPS = LN_THREADS / 32;
constexpr int LN_MAX_CHUNKS = 1024;    // max pass-1 partials per row
constexpr int LN_MAX_ROWS = 8;         // max rows fused per normalize block
constexpr int LN_BPSM = 4;             // resident blocks per SM (32 warps/SM)
constexpr int LN_WAVE = 142 * LN_BPSM; // one full wave of blocks

// One (sum, sumsq) pair per (row, chunk) of the current row group; written before it is read.
__device__ double g_part[2 * LN_MAX_ROWS * LN_MAX_CHUNKS];

// Block-wide reduction of (sum, sumsq). All threads must call it; thread 0 gets the totals.
__device__ __forceinline__ void ln_block_sum(double ds, double dq, double* sh, double& S, double& Q) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ds += __shfl_down_sync(0xffffffffu, ds, off);
        dq += __shfl_down_sync(0xffffffffu, dq, off);
    }
    if (lane == 0) {
        sh[2 * wid] = ds;
        sh[2 * wid + 1] = dq;
    }
    __syncthreads();
    if (tid == 0) {
        S = 0.0;
        Q = 0.0;
        for (int i = 0; i < LN_WARPS; ++i) {
            S += sh[2 * i];
            Q += sh[2 * i + 1];
        }
    }
}

__device__ __forceinline__ void ln_acc4(const float4 x, float& s, float& q) {
    s += (x.x + x.y) + (x.z + x.w);
    q += (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
}

__device__ __forceinline__ void ln_apply(const float4 x, const float4 w, const float4 b,
                                         float m, float iv, float4& y) {
    y.x = (x.x - m) * iv * w.x + b.x;
    y.y = (x.y - m) * iv * w.y + b.y;
    y.z = (x.z - m) * iv * w.z + b.z;
    y.w = (x.w - m) * iv * w.w + b.w;
}

// Pass 1: per (row, chunk) partial sum / sum-of-squares. blockIdx.x = chunk, blockIdx.y = row.
// Plain loads so this group's lines stay resident in L2 for pass 2.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_partial_kernel(const float* __restrict__ input, int row0, int nrows, long long cols,
                         long long nvec, int pchunks, double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    const int tid = threadIdx.x;
    const int rl = blockIdx.y;
    const int chunk = blockIdx.x;
    if (rl >= nrows) return;

    const float* __restrict__ row = input + (long long)(row0 + rl) * cols;
    float s = 0.0f, q = 0.0f;

    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / pchunks;
        const long long v1 = nvec * (long long)(chunk + 1) / pchunks;
        const float4* __restrict__ p = reinterpret_cast<const float4*>(row);
        const long long step = LN_THREADS;
        long long v = v0 + tid;
        for (; v + 7 * step < v1; v += 8 * step) {
            float4 t[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) t[i] = __ldg(&p[v + (long long)i * step]);
#pragma unroll
            for (int i = 0; i < 8; ++i) ln_acc4(t[i], s, q);
        }
        for (; v + 3 * step < v1; v += 4 * step) {
            float4 t[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) t[i] = __ldg(&p[v + (long long)i * step]);
#pragma unroll
            for (int i = 0; i < 4; ++i) ln_acc4(t[i], s, q);
        }
        for (; v + step < v1; v += 2 * step) {
            const float4 a = __ldg(&p[v]);
            const float4 b = __ldg(&p[v + step]);
            ln_acc4(a, s, q);
            ln_acc4(b, s, q);
        }
        for (; v < v1; v += step) ln_acc4(__ldg(&p[v]), s, q);
    } else {
        const long long c0 = cols * (long long)chunk / pchunks;
        const long long c1 = cols * (long long)(chunk + 1) / pchunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS) {
            const float x = row[c];
            s += x;
            q += x * x;
        }
    }

    double S = 0.0, Q = 0.0;
    ln_block_sum((double)s, (double)q, sh, S, Q);
    if (tid == 0) {
        part[2 * (rl * pchunks + chunk)] = S;
        part[2 * (rl * pchunks + chunk) + 1] = Q;
    }
}

// Vector normalize of every row of the group for this block's column chunk.
// weight/bias are loaded once per position and reused across the group's rows.
// NR>0 fixes the row count so the row loop unrolls and m/iv stay in registers.
template <int NR>
__device__ __forceinline__ void ln_norm_vec(const float4* __restrict__ ip, float4* __restrict__ op,
                                            long long rstride4, const float4* __restrict__ wp,
                                            const float4* __restrict__ bp, const float* s_mean,
                                            const float* s_inv, long long v0, long long v1, int nrd) {
    const int nr = (NR > 0) ? NR : nrd;
    float mm[LN_MAX_ROWS], ii[LN_MAX_ROWS];
    if (NR > 0) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            mm[r] = s_mean[r];
            ii[r] = s_inv[r];
        }
    }
    const long long step = LN_THREADS;
    long long v = v0 + (long long)threadIdx.x;
    for (; v + 3 * step < v1; v += 4 * step) {
        float4 w[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(&wp[v + (long long)i * step]);
            b[i] = __ldg(&bp[v + (long long)i * step]);
        }
#pragma unroll
        for (int rl = 0; rl < nr; ++rl) {
            const float4* __restrict__ ir = ip + (long long)rl * rstride4;
            float4* __restrict__ orr = op + (long long)rl * rstride4;
            const float m = (NR > 0) ? mm[rl] : s_mean[rl];
            const float iv = (NR > 0) ? ii[rl] : s_inv[rl];
            float4 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = __ldcs(&ir[v + (long long)i * step]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 y;
                ln_apply(x[i], w[i], b[i], m, iv, y);
                __stcs(&orr[v + (long long)i * step], y);
            }
        }
    }
    for (; v < v1; v += step) {
        const float4 w0 = __ldg(&wp[v]);
        const float4 b0 = __ldg(&bp[v]);
#pragma unroll
        for (int rl = 0; rl < nr; ++rl) {
            const float4* __restrict__ ir = ip + (long long)rl * rstride4;
            float4* __restrict__ orr = op + (long long)rl * rstride4;
            const float m = (NR > 0) ? mm[rl] : s_mean[rl];
            const float iv = (NR > 0) ? ii[rl] : s_inv[rl];
            float4 y;
            ln_apply(__ldcs(&ir[v]), w0, b0, m, iv, y);
            __stcs(&orr[v], y);
        }
    }
}

// Scalar normalize (odd / unaligned column counts).
__device__ __forceinline__ void ln_norm_scalar(const float* __restrict__ input,
                                               const float* __restrict__ weight,
                                               const float* __restrict__ bias,
                                               float* __restrict__ output, int row0, int nrows,
                                               long long cols, const float* s_mean,
                                               const float* s_inv, long long c0, long long c1) {
    const int tid = threadIdx.x;
    for (int rl = 0; rl < nrows; ++rl) {
        const float* __restrict__ r = input + (long long)(row0 + rl) * cols;
        float* __restrict__ o = output + (long long)(row0 + rl) * cols;
        const float m = s_mean[rl];
        const float iv = s_inv[rl];
        for (long long c = c0 + tid; c < c1; c += LN_THREADS)
            o[c] = (r[c] - m) * iv * weight[c] + bias[c];
    }
}

// Pass 2: reduce this row group's pass-1 partials for every row, then normalize one column
// chunk of every row of the group. blockIdx.x = chunk.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols, float eps,
                 long long nvec, int pchunks, int nchunks, const double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    __shared__ float s_mean[LN_MAX_ROWS], s_inv[LN_MAX_ROWS];
    const int tid = threadIdx.x;
    const int chunk = blockIdx.x;

    for (int rl = 0; rl < nrows; ++rl) {
        double ps = 0.0, pq = 0.0;
        for (int c = tid; c < pchunks; c += LN_THREADS) {
            ps += part[2 * (rl * pchunks + c)];
            pq += part[2 * (rl * pchunks + c) + 1];
        }
        double S = 0.0, Q = 0.0;
        ln_block_sum(ps, pq, sh, S, Q);
        if (tid == 0) {
            const double mean = S / (double)cols;
            double var = Q / (double)cols - mean * mean;
            if (var < 0.0) var = 0.0;
            s_mean[rl] = (float)mean;
            s_inv[rl] = rsqrtf((float)var + eps);
        }
        __syncthreads();  // sh may be reused; also publishes s_mean/s_inv
    }

    if (nvec > 0) {
        const float4* __restrict__ ip = reinterpret_cast<const float4*>(input) + (long long)row0 * nvec;
        float4* __restrict__ op = reinterpret_cast<float4*>(output) + (long long)row0 * nvec;
        const float4* __restrict__ wp = reinterpret_cast<const float4*>(weight);
        const float4* __restrict__ bp = reinterpret_cast<const float4*>(bias);
        const long long v0 = nvec * (long long)chunk / nchunks;
        const long long v1 = nvec * (long long)(chunk + 1) / nchunks;
        if (nrows == 2)
            ln_norm_vec<2>(ip, op, nvec, wp, bp, s_mean, s_inv, v0, v1, nrows);
        else if (nrows == 1)
            ln_norm_vec<1>(ip, op, nvec, wp, bp, s_mean, s_inv, v0, v1, nrows);
        else
            ln_norm_vec<0>(ip, op, nvec, wp, bp, s_mean, s_inv, v0, v1, nrows);
    } else {
        const long long c0 = cols * (long long)chunk / nchunks;
        const long long c1 = cols * (long long)(chunk + 1) / nchunks;
        ln_norm_scalar(input, weight, bias, output, row0, nrows, cols, s_mean, s_inv, c0, c1);
    }
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const bool aligned =
        ((((uintptr_t)input | (uintptr_t)output | (uintptr_t)weight | (uintptr_t)bias) & 15u) == 0);
    const long long nvec = (aligned && ((cols & 3) == 0)) ? (cols >> 2) : 0;
    const long long units = (nvec > 0) ? nvec : cols;
    long long cap = units / LN_THREADS;  // >= 1 unit per thread per chunk
    if (cap < 1) cap = 1;

    // Rows per group: keep one group's input plus weight/bias inside the 96 MB L2 so pass 2
    // re-reads the input from L2 and weight/bias stay resident across groups.
    const long long row_bytes = cols * 4;
    long long g = (72LL << 20) / row_bytes - 2;
    if (g < 1) g = 1;
    if (g > LN_MAX_ROWS) g = LN_MAX_ROWS;
    const int grp = (int)g;

    for (int r0 = 0; r0 < rows; r0 += grp) {
        const int rn = (rows - r0 < grp) ? (rows - r0) : grp;

        long long w1 = LN_WAVE / rn;   // pass 1: one wave of (row, chunk) blocks
        if (w1 < 1) w1 = 1;
        if (w1 > cap) w1 = cap;
        if (w1 > LN_MAX_CHUNKS) w1 = LN_MAX_CHUNKS;
        const int pchunks = (int)w1;

        long long w2 = LN_WAVE;        // pass 2: one wave of fused-row blocks
        if (w2 > cap) w2 = cap;
        const int nchunks = (int)w2;

        const dim3 g1((unsigned)pchunks, (unsigned)rn);
        layernorm_partial_kernel<<<g1, LN_THREADS, 0, stream>>>(input, r0, rn, cols, nvec, pchunks, g_part);
        const dim3 g2((unsigned)nchunks);
        layernorm_kernel<<<g2, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                       nvec, pchunks, nchunks, g_part);
    }
}
