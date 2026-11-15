// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Round 8 rewrite of round 7.
// Missing reuse: pass 2 keeps the proven per-row block layout (one block = one row's column
// chunk) but the grid is now transposed to (rows, chunks) so the rn blocks that share a column
// chunk are scheduled back-to-back: the same weight/bias lines are consumed by consecutive blocks
// while they are still hot in L2 (previously a row's chunk and the next row's chunk of the same
// columns were a full wave apart, by which time weight/bias had been pushed out by the input and
// output streams). Group sizing stays at round 5's measured-best 3 rows (48 MB input + 32 MB
// weight/bias inside the 96 MB L2), output is streamed with __stcs, pass-2 input is read last-use
// with __ldcs and the chunk walk is reversed so the freshest lines are consumed first.
// Cross-block exchange: one deterministic (sum, sumsq) double partial per (row, chunk) from pass 1,
// re-reduced in-block by each normalize block -- no atomics, no zeroing pass.
// Exposed load latency: 4 blocks/SM (32 warps), pass-1 8/4/2/1 float4 cascade, pass-2 six
// independent loads per iteration, both grids sized to one full wave (no tail imbalance).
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

// Pass 1: per (row, chunk) partial sum / sum-of-squares. blockIdx.x = row, blockIdx.y = chunk.
// Plain loads so this group's lines stay resident in L2 for pass 2.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_partial_kernel(const float* __restrict__ input, int row0, int nrows, long long cols,
                         long long nvec, int pchunks, double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    const int tid = threadIdx.x;
    const int rl = blockIdx.x;   // grid.x == nrows, always valid
    const int chunk = blockIdx.y;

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
// blockIdx.x = row, blockIdx.y = chunk (reversed) so the blocks sharing a weight/bias slice run
// together and hit L2 while those lines are hot.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols, float eps,
                 long long nvec, int nchunks, const double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    __shared__ float s_mean, s_inv;
    const int tid = threadIdx.x;
    const int rl = blockIdx.x;   // grid.x == nrows, always valid
    const int chunk = nchunks - 1 - (int)blockIdx.y;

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

    // Rows per group: keep one group's input plus the 2*row_bytes of shared weight/bias inside the
    // 96 MB L2 so pass 2 re-reads the input from L2 and weight/bias stay resident across groups.
    const long long row_bytes = cols * 4;
    long long g = (80LL << 20) / row_bytes - 2;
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
        // grid = (row, chunk): the rn blocks sharing a column chunk are scheduled adjacently.
        const dim3 grid((unsigned)rn, (unsigned)chunks);
        layernorm_partial_kernel<<<grid, LN_THREADS, 0, stream>>>(input, r0, rn, cols, nvec, chunks, g_part);
        layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                         nvec, chunks, g_part);
    }
}
