// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Rewrite of round 7.
// Missing reuse: the normalize pass now fuses EVERY row of a row group into one block per column
// chunk, so the shared weight/bias slice is loaded once per group instead of once per row. For the
// canonical case weight/bias L2 reads drop from 16 x 32 MB = 512 MB to 6 x 32 MB = 192 MB. The
// round-5 group sizing is kept (3 rows = 48 MB input + 32 MB weight/bias inside the 96 MB L2,
// output streamed with __stcs, pass-2 input read last-use with __ldcs, chunk walk reversed) because
// it measured best. Cross-block exchange: still exactly one deterministic (sum, sumsq) double
// partial per (row, chunk) from pass 1, re-reduced in-block per row -- no atomics, no zeroing pass.
// Exposed load latency: 4 blocks/SM (32 warps), pass 1 keeps the 8/4/2/1 float4 cascade, pass 2
// issues 5 independent loads (3 input + weight + bias) per iteration through a compile-time row
// count, and both grids are sized to exactly one full wave.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int LN_THREADS = 256;
constexpr int LN_WARPS = LN_THREADS / 32;
constexpr int LN_MAX_CHUNKS = 640;      // max partials per row
constexpr int LN_MAX_ROWS = 8;          // max rows per launch (a row group)
constexpr int LN_BPSM = 4;              // resident blocks per SM (32 warps/SM)
constexpr int LN_WAVE = 142 * LN_BPSM;  // one full wave of blocks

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

// Normalize R rows of the group for one column chunk: weight/bias loaded once, then R independent
// input loads issued together (register reuse in place of the apply result).
template <int R>
__device__ __forceinline__ void ln_rows_vec(const float4* __restrict__ ip, float4* __restrict__ op,
                                            const float4* __restrict__ wp, const float4* __restrict__ bp,
                                            long long rowbase, long long nvec, long long v0, long long v1,
                                            const float* __restrict__ sm, const float* __restrict__ si) {
    float mm[R], ii[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { mm[r] = sm[r]; ii[r] = si[r]; }
    const long long step = LN_THREADS;
    const long long obase = rowbase * nvec;
    for (long long v = v0 + threadIdx.x; v < v1; v += step) {
        const float4 w = __ldg(wp + v);
        const float4 b = __ldg(bp + v);
        float4 x[R];
#pragma unroll
        for (int r = 0; r < R; ++r) x[r] = __ldcs(ip + obase + (long long)r * nvec + v);
#pragma unroll
        for (int r = 0; r < R; ++r) ln_apply(x[r], w, b, mm[r], ii[r], x[r]);
#pragma unroll
        for (int r = 0; r < R; ++r) __stcs(op + obase + (long long)r * nvec + v, x[r]);
    }
}

// Pass 1: per (row, chunk) partial sum / sum-of-squares. blockIdx.x = chunk, blockIdx.y = row.
// Plain loads so this group's lines stay resident in L2 for pass 2.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_partial_kernel(const float* __restrict__ input, int row0, int nrows, long long cols,
                         long long nvec, int pchunks, double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    const int tid = threadIdx.x;
    const int rl = blockIdx.y;   // grid.y == nrows, always valid
    const int chunk = blockIdx.x;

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

// Pass 2: per column chunk, reduce the pass-1 partials of every row of the group -> mean/rstd, then
// normalize that chunk of all those rows with one weight/bias load. blockIdx.x = chunk, walked in
// reverse so the lines pass 1 touched last are consumed first.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols, float eps,
                 long long nvec, int nchunks, int pchunks, const double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    __shared__ float s_mean[LN_MAX_ROWS], s_inv[LN_MAX_ROWS];
    const int tid = threadIdx.x;
    const int chunk = nchunks - 1 - (int)blockIdx.x;

    // Cross-block exchange: re-reduce this group's partials (they live in L2), one row at a time.
    for (int r = 0; r < nrows; ++r) {
        const double* __restrict__ pr = part + 2 * (long long)r * pchunks;
        double ps = 0.0, pq = 0.0;
        for (int c = tid; c < pchunks; c += LN_THREADS) {
            ps += pr[2 * c];
            pq += pr[2 * c + 1];
        }
        double S = 0.0, Q = 0.0;
        ln_block_sum(ps, pq, sh, S, Q);
        if (tid == 0) {
            const double mean = S / (double)cols;
            double var = Q / (double)cols - mean * mean;
            if (var < 0.0) var = 0.0;
            s_mean[r] = (float)mean;
            s_inv[r] = rsqrtf((float)var + eps);
        }
        __syncthreads();
    }

    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / nchunks;
        const long long v1 = nvec * (long long)(chunk + 1) / nchunks;
        const float4* __restrict__ ip = reinterpret_cast<const float4*>(input);
        float4* __restrict__ op = reinterpret_cast<float4*>(output);
        const float4* __restrict__ wp = reinterpret_cast<const float4*>(weight);
        const float4* __restrict__ bp = reinterpret_cast<const float4*>(bias);
        switch (nrows) {
            case 1: ln_rows_vec<1>(ip, op, wp, bp, row0, nvec, v0, v1, s_mean, s_inv); break;
            case 2: ln_rows_vec<2>(ip, op, wp, bp, row0, nvec, v0, v1, s_mean, s_inv); break;
            case 3: ln_rows_vec<3>(ip, op, wp, bp, row0, nvec, v0, v1, s_mean, s_inv); break;
            default: {
                const long long step = LN_THREADS;
                for (long long v = v0 + tid; v < v1; v += step) {
                    const float4 w = __ldg(wp + v);
                    const float4 b = __ldg(bp + v);
                    for (int r = 0; r < nrows; ++r) {
                        const long long off = (long long)(row0 + r) * nvec + v;
                        float4 y;
                        ln_apply(__ldcs(ip + off), w, b, s_mean[r], s_inv[r], y);
                        __stcs(op + off, y);
                    }
                }
            }
        }
    } else {
        const long long c0 = cols * (long long)chunk / nchunks;
        const long long c1 = cols * (long long)(chunk + 1) / nchunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS) {
            const float w = __ldg(weight + c);
            const float b = __ldg(bias + c);
            for (int r = 0; r < nrows; ++r) {
                const long long idx = (long long)(row0 + r) * cols + c;
                output[idx] = (input[idx] - s_mean[r]) * s_inv[r] * w + b;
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
    long long cap = units / LN_THREADS;   // >= 1 unit per thread per chunk
    if (cap < 1) cap = 1;

    // Rows per group: keep one group's input plus the 2*row_bytes of shared weight/bias inside the
    // 96 MB L2 so pass 2 re-reads the input from L2 and weight/bias stay resident across groups.
    const long long row_bytes = cols * 4;
    long long g = (80LL << 20) / row_bytes - 2;
    if (g < 1) g = 1;
    if (g > LN_MAX_ROWS) g = LN_MAX_ROWS;
    const int grp = (int)g;

    for (int r0 = 0; r0 < rows; r0 += grp) {
        const int rn = (rows - r0 < grp) ? (rows - r0) : grp;
        // Pass 1: one full wave of (row, chunk) blocks.
        long long w1 = LN_WAVE / rn;
        if (w1 < 1) w1 = 1;
        if (w1 > cap) w1 = cap;
        if (w1 > LN_MAX_CHUNKS) w1 = LN_MAX_CHUNKS;
        const int pchunks = (int)w1;
        // Pass 2: one full wave of column-chunk blocks, each covering all rn rows of the group.
        long long w2 = LN_WAVE;
        if (w2 > cap) w2 = cap;
        if (w2 > LN_MAX_CHUNKS) w2 = LN_MAX_CHUNKS;
        const int nchunks = (int)w2;
        layernorm_partial_kernel<<<dim3((unsigned)pchunks, (unsigned)rn), LN_THREADS, 0, stream>>>(
            input, r0, rn, cols, nvec, pchunks, g_part);
        layernorm_kernel<<<dim3((unsigned)nchunks), LN_THREADS, 0, stream>>>(
            input, weight, bias, output, r0, rn, cols, eps, nvec, nchunks, pchunks, g_part);
    }
}
