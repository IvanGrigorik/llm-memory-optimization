// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Round 3 rewrite of round 2.
// Missing reuse: rows are processed in groups sized so that one group's input (plus its output)
// stays inside the 96 MB L2 across the two passes, so the normalize pass re-reads its input from
// L2 instead of DRAM. Pass-2 output stores are streaming (__stcs) and its input loads are
// last-use (__ldcs) so the group input and the shared weight/bias are not evicted; pass 2 walks
// chunks in reverse so it consumes the freshest cached lines first. The grid is one full wave of
// two blocks per SM so there is no tail imbalance. Exposed load latency: eight independent float4
// loads per iteration in the stats pass (4-way and scalar tails), four in the normalize pass.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int LN_THREADS = 256;
constexpr int LN_WARPS = LN_THREADS / 32;
constexpr int LN_MAX_CHUNKS = 256;
constexpr int LN_MAX_ROWS = 16;      // max rows per launch (a row group)
constexpr int LN_UNROLL = 8;         // independent float4 loads per stats iteration
constexpr int LN_WAVE_BLOCKS = 284;  // 142 SMs x 2 resident blocks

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
// Loads are plain (non-streaming) so this group's lines are left resident in L2 for pass 2.
__global__ void __launch_bounds__(LN_THREADS, 2)
layernorm_partial_kernel(const float* __restrict__ input, int row0, int nrows, long long cols,
                         long long nvec, int chunks, double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    const int tid = threadIdx.x;
    const int rl = blockIdx.x;
    const int chunk = blockIdx.y;
    if (rl >= nrows) return;

    const float* __restrict__ row = input + (long long)(row0 + rl) * cols;
    float s = 0.0f, q = 0.0f;

    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / chunks;
        const long long v1 = nvec * (long long)(chunk + 1) / chunks;
        const float4* __restrict__ p = reinterpret_cast<const float4*>(row);
        const long long step = LN_THREADS;
        long long v = v0 + tid;
        for (; v + (LN_UNROLL - 1) * step < v1; v += LN_UNROLL * step) {
            float4 t[LN_UNROLL];
#pragma unroll
            for (int i = 0; i < LN_UNROLL; ++i) t[i] = __ldg(&p[v + (long long)i * step]);
#pragma unroll
            for (int i = 0; i < LN_UNROLL; ++i) ln_acc4(t[i], s, q);
        }
        for (; v + 3 * step < v1; v += 4 * step) {
            const float4 a = __ldg(&p[v]);
            const float4 b = __ldg(&p[v + step]);
            const float4 c = __ldg(&p[v + 2 * step]);
            const float4 d = __ldg(&p[v + 3 * step]);
            ln_acc4(a, s, q);
            ln_acc4(b, s, q);
            ln_acc4(c, s, q);
            ln_acc4(d, s, q);
        }
        for (; v < v1; v += step) ln_acc4(__ldg(&p[v]), s, q);
    } else {
        const long long c0 = cols * (long long)chunk / chunks;
        const long long c1 = cols * (long long)(chunk + 1) / chunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS) {
            const float x = row[c];
            s += x;
            q += x * x;
        }
    }

    double S = 0.0, Q = 0.0;
    ln_block_sum((double)s, (double)q, sh, S, Q);
    if (tid == 0) {
        part[2 * (rl * chunks + chunk)] = S;
        part[2 * (rl * chunks + chunk) + 1] = Q;
    }
}

// Pass 2: reduce this row's partials -> mean/rstd, then normalize one chunk of that row.
// Chunks are visited in reverse so the lines pass 1 touched last are consumed first.
__global__ void __launch_bounds__(LN_THREADS, 2)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols, float eps,
                 long long nvec, int chunks, const double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    __shared__ float s_mean, s_inv;
    const int tid = threadIdx.x;
    const int rl = blockIdx.x;
    if (rl >= nrows) return;
    const int chunk = chunks - 1 - (int)blockIdx.y;

    double ps = 0.0, pq = 0.0;
    for (int c = tid; c < chunks; c += LN_THREADS) {
        ps += part[2 * (rl * chunks + c)];
        pq += part[2 * (rl * chunks + c) + 1];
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
        const long long v0 = nvec * (long long)chunk / chunks;
        const long long v1 = nvec * (long long)(chunk + 1) / chunks;
        const float4* __restrict__ ip = reinterpret_cast<const float4*>(row);
        float4* __restrict__ op = reinterpret_cast<float4*>(orow);
        const float4* __restrict__ wp = reinterpret_cast<const float4*>(weight);
        const float4* __restrict__ bp = reinterpret_cast<const float4*>(bias);
        const long long step = LN_THREADS;
        long long v = v0 + tid;
        for (; v + 3 * step < v1; v += 4 * step) {
            const float4 x0 = __ldcs(&ip[v]);
            const float4 x1 = __ldcs(&ip[v + step]);
            const float4 x2 = __ldcs(&ip[v + 2 * step]);
            const float4 x3 = __ldcs(&ip[v + 3 * step]);
            float4 y0, y1, y2, y3;
            ln_apply(x0, __ldg(&wp[v]), __ldg(&bp[v]), m, iv, y0);
            ln_apply(x1, __ldg(&wp[v + step]), __ldg(&bp[v + step]), m, iv, y1);
            ln_apply(x2, __ldg(&wp[v + 2 * step]), __ldg(&bp[v + 2 * step]), m, iv, y2);
            ln_apply(x3, __ldg(&wp[v + 3 * step]), __ldg(&bp[v + 3 * step]), m, iv, y3);
            __stcs(&op[v], y0);
            __stcs(&op[v + step], y1);
            __stcs(&op[v + 2 * step], y2);
            __stcs(&op[v + 3 * step], y3);
        }
        for (; v < v1; v += step) {
            float4 y;
            ln_apply(__ldcs(&ip[v]), __ldg(&wp[v]), __ldg(&bp[v]), m, iv, y);
            __stcs(&op[v], y);
        }
    } else {
        const long long c0 = cols * (long long)chunk / chunks;
        const long long c1 = cols * (long long)(chunk + 1) / chunks;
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

    // Rows per launch: keep one group's input + output (2 * row bytes) inside the 96 MB L2 so
    // pass 2 finds its input still cached and weight/bias stay resident across groups.
    const long long row_bytes = cols * 4;
    long long g = (64LL << 20) / (2 * row_bytes);
    if (g < 1) g = 1;
    if (g > 8) g = 8;
    const int grp = (int)g;

    for (int r0 = 0; r0 < rows; r0 += grp) {
        const int rn = (rows - r0 < grp) ? (rows - r0) : grp;
        long long want = LN_WAVE_BLOCKS / rn;
        if (want < 1) want = 1;
        const long long cap = units / LN_THREADS;
        if (cap >= 1 && want > cap) want = cap;
        if (want > LN_MAX_CHUNKS) want = LN_MAX_CHUNKS;
        const int chunks = (int)want;
        const dim3 grid((unsigned)rn, (unsigned)chunks);
        layernorm_partial_kernel<<<grid, LN_THREADS, 0, stream>>>(input, r0, rn, cols, nvec, chunks, g_part);
        layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                         nvec, chunks, g_part);
    }
}
