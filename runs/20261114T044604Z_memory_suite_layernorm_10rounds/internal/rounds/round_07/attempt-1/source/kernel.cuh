// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Rewrite of round 5.
// Missing reuse: rows are still processed in groups, but the group is now sized so that one group's
// input plus the shared weight/bias (2 * row_bytes) occupy at most ~2/3 of the 96 MB L2, leaving
// headroom for the streaming output writes. For the canonical case that means 2 rows (32 MB input
// + 32 MB weight/bias) instead of round 5's 3 rows (48 + 32 MB, which with the write stream pushed
// the working set past L2 and turned pass 2's re-read back into DRAM traffic). Pass-2 stores stay
// __stcs (evict first) and its input loads __ldcs (last use); pass 2 walks chunks in reverse so it
// consumes the freshest lines first.
// Cross-block exchange: exactly one deterministic (sum, sumsq) double partial per (row, chunk) is
// published to L2 by pass 1 and re-reduced in-block by every normalize block -- no global atomics,
// no zeroing pass, no extra launch.
// Exposed load latency: 4 blocks/SM (32 warps/SM) in both passes, 8 independent float4 loads per
// pass-1 iteration (8/4/2/1 cascade) and 6 independent loads (2 input + 2 weight + 2 bias) per
// pass-2 iteration, with both grids sized to exactly one full wave so there is no tail imbalance.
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

// Pass 1: per (row, chunk) partial sum / sum-of-squares. blockIdx.x = chunk, blockIdx.y = row.
// Plain __ldg loads so this group's lines are left resident in L2 for pass 2.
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

// Pass 2: reduce this row's pass-1 partials -> mean/rstd, then normalize one chunk of that row.
// blockIdx.x = chunk, walked in reverse so the lines pass 1 touched last are consumed first.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols, float eps,
                 long long nvec, int nchunks, const double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    __shared__ float s_mean, s_inv;
    const int tid = threadIdx.x;
    const int rl = blockIdx.y;   // grid.y == nrows, always valid
    const int chunk = nchunks - 1 - (int)blockIdx.x;

    // Cross-block exchange: this block re-reduces the row's partials (they live in L2).
    double ps = 0.0, pq = 0.0;
    for (int c = tid; c < nchunks; c += LN_THREADS) {
        ps += part[2 * (rl * nchunks + c)];
        pq += part[2 * (rl * nchunks + c) + 1];
    }
    double S = 0.0, Q = 0.0;
    ln_block_sum(ps, pq, sh, S, Q);
    if (tid == 0) {
        const double mean = S / (double)cols;
        double var = Q / (double)cols - mean * mean;
        if (var < 0.0) var = 0.0;
        s_mean = (float)mean;
        s_inv = rsqrtf((float)var + eps);
    }
    __syncthreads();
    const float m = s_mean;
    const float iv = s_inv;

    const long long off = (long long)(row0 + rl) * cols;
    const float* __restrict__ row = input + off;
    float* __restrict__ orow = output + off;

    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / nchunks;
        const long long v1 = nvec * (long long)(chunk + 1) / nchunks;
        const float4* __restrict__ ip = reinterpret_cast<const float4*>(row);
        float4* __restrict__ op = reinterpret_cast<float4*>(orow);
        const float4* __restrict__ wp = reinterpret_cast<const float4*>(weight);
        const float4* __restrict__ bp = reinterpret_cast<const float4*>(bias);
        const long long step = LN_THREADS;
        long long v = v0 + tid;
        // Two positions in flight: 2 input + 2 weight + 2 bias loads issued together.
        for (; v + step < v1; v += 2 * step) {
            const float4 x0 = __ldcs(&ip[v]);
            const float4 x1 = __ldcs(&ip[v + step]);
            const float4 w0 = __ldg(&wp[v]);
            const float4 w1 = __ldg(&wp[v + step]);
            const float4 b0 = __ldg(&bp[v]);
            const float4 b1 = __ldg(&bp[v + step]);
            float4 y0, y1;
            ln_apply(x0, w0, b0, m, iv, y0);
            ln_apply(x1, w1, b1, m, iv, y1);
            __stcs(&op[v], y0);
            __stcs(&op[v + step], y1);
        }
        for (; v < v1; v += step) {
            float4 y;
            ln_apply(__ldcs(&ip[v]), __ldg(&wp[v]), __ldg(&bp[v]), m, iv, y);
            __stcs(&op[v], y);
        }
    } else {
        const long long c0 = cols * (long long)chunk / nchunks;
        const long long c1 = cols * (long long)(chunk + 1) / nchunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS)
            orow[c] = (row[c] - m) * iv * weight[c] + bias[c];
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

    // Rows per group: keep one group's input plus the 2*row_bytes of shared weight/bias inside a
    // 64 MB slice of the 96 MB L2, so the write stream cannot evict them and pass 2's re-read of
    // the input is an L2 hit (canonical case: 2 rows = 32 MB input + 32 MB weight/bias).
    const long long row_bytes = cols * 4;
    long long g = (64LL << 20) / row_bytes - 2;
    if (g < 1) g = 1;
    if (g > LN_MAX_ROWS) g = LN_MAX_ROWS;
    const int grp = (int)g;

    for (int r0 = 0; r0 < rows; r0 += grp) {
        const int rn = (rows - r0 < grp) ? (rows - r0) : grp;
        long long w = LN_WAVE / rn;   // one full wave of (row, chunk) blocks
        if (w < 1) w = 1;
        if (w > cap) w = cap;
        if (w > LN_MAX_CHUNKS) w = LN_MAX_CHUNKS;
        const int chunks = (int)w;
        const dim3 grid((unsigned)chunks, (unsigned)rn);
        layernorm_partial_kernel<<<grid, LN_THREADS, 0, stream>>>(input, r0, rn, cols, nvec, chunks, g_part);
        layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                         nvec, chunks, g_part);
    }
}
