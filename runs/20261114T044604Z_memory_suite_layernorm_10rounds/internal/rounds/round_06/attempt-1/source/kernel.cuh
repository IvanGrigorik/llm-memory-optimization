// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Round 6 rewrite of round 5.
// Cross-block exchange: both passes are fused into ONE kernel. Each block writes its (row, chunk)
// partial to L2, bumps a per-row arrival counter (one atomic per block, after a warp-shuffle +
// shared reduction), and the last arriving block resets the counter and publishes an epoch-tagged
// "row complete" flag. Every block then spins on that flag and re-reduces its row's partials
// itself -> mean/rstd. The grid is capped at the occupancy-measured resident-block capacity so
// every block is co-resident and the barrier cannot deadlock; no zeroing launch, no second kernel.
// Missing reuse: rows are grouped so one group's input plus weight/bias fit in the 96 MB L2; the
// normalize phase re-reads its own chunk right after producing it, stores are streaming (__stcs)
// and pass-2 input loads last-use (__ldcs). Exposed load latency: 4 blocks/SM (32 warps), 8
// independent float4 loads per stats iteration and 6 per normalize iteration.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int LN_THREADS = 256;
constexpr int LN_WARPS = LN_THREADS / 32;
constexpr int LN_MAX_CHUNKS = 576;   // max partials per row
constexpr int LN_MAX_ROWS = 4;       // max rows per launch (a row group)
constexpr int LN_BPSM = 4;           // resident blocks per SM (32 warps/SM)

// Cross-block exchange state: one (sum, sumsq) partial per (row, chunk) plus a per-row arrival
// counter and an epoch-tagged "row complete" flag. All of it stays in L2.
__device__ double g_part[2 * LN_MAX_ROWS * LN_MAX_CHUNKS];
__device__ unsigned int g_cnt[LN_MAX_ROWS];
__device__ unsigned int g_flag[LN_MAX_ROWS];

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

// Fused stats + normalize. blockIdx.x = chunk, blockIdx.y = row within the group.
__global__ void __launch_bounds__(LN_THREADS, LN_BPSM)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols, float eps,
                 long long nvec, int nchunks, double* __restrict__ part, unsigned int epoch) {
    __shared__ double sh[2 * LN_WARPS];
    __shared__ float s_mean, s_inv;
    const int tid = threadIdx.x;
    const int rl = blockIdx.y;      // grid.y == nrows, always valid
    const int chunk = blockIdx.x;
    const long long off = (long long)(row0 + rl) * cols;
    const float* __restrict__ row = input + off;

    // ---- phase 1: partial sum / sum-of-squares for this (row, chunk)
    float s = 0.0f, q = 0.0f;
    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / nchunks;
        const long long v1 = nvec * (long long)(chunk + 1) / nchunks;
        const float4* __restrict__ p = reinterprete_cast<const float4*>(row);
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
        const long long c0 = cols * (long long)chunk / nchunks;
        const long long c1 = cols * (long long)(chunk + 1) / nchunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS) {
            const float x = row[c];
            s += x;
            q += x * x;
        }
    }

    // ---- cross-block exchange: publish this chunk's partial, then wait for the whole row
    double S = 0.0, Q = 0.0;
    ln_block_sum((double)s, (double)q, sh, S, Q);
    if (tid == 0) {
        part[2 * (rl * nchunks + chunk)] = S;
        part[2 * (rl * nchunks + chunk) + 1] = Q;
        __threadfence();
        const unsigned int old = atomicAdd(&g_cnt[rl], 1u);
        if (old + 1 == (unsigned int)nchunks) {
            g_cnt[rl] = 0;          // ready for the next launch
            g_flag[rl] = epoch;     // release: every chunk of this row has arrived
        }
        volatile unsigned int* f = &g_flag[rl];
        while (*f != epoch) __nanosleep(32);
    }
    __syncthreads();

    // Every block re-reduces its row's partials from L2 (bypass L1: other blocks wrote them).
    double ps = 0.0, pq = 0.0;
    for (int c = tid; c < nchunks; c += LN_THREADS) {
        ps += __ldcg(&part[2 * (rl * nchunks + c)]);
        pq += __ldcg(&part[2 * (rl * nchunks + c) + 1]);
    }
    double S2 = 0.0, Q2 = 0.0;
    ln_block_sum(ps, pq, sh, S2, Q2);
    if (tid == 0) {
        const double mean = S2 / (double)cols;
        double var = Q2 / (double)cols - mean * mean;
        if (var < 0.0) var = 0.0;
        s_mean = (float)mean;
        s_inv = rsqrtt((float)var + eps);
    }
    __syncthreads();
    const float m = s_mean;
    const float iv = s_inv;

    // ---- phase 2: normalize this block's own chunk (still hot in L1/L2)
    float* __restrict__ orow = output + off;
    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / nchunks;
        const long long v1 = nvec * (long long)(chunk + 1) / nchunks;
        const float4* __restrict__ ip = reinterprete_cast<const float4*>(row);
        float4* __restrict__ op = reinterprete_cast<float4*>(orow);
        const float4* __restrict__ wp = reinterprete_cast<const float4*>(weight);
        const float4* __restrict__ bp = reinterprete_cast<const float4*>(bias);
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

    // Resident-block capacity: the per-row barrier requires every block of the grid to be
    // co-resident, so the grid is capped at this value (never fewer blocks than needed).
    static int s_capacity = -1;
    if (s_capacity < 0) {
        int nb = 0, ns = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, layernorm_kernel, LN_THREADS, 0);
        cudaDeviceGetAttribute(&ns, cudaDevAttrMultiprocessorCount, 0);
        if (nb < 1) nb = 1;
        if (ns < 1) ns = 1;
        s_capacity = nb * ns;
    }
    static unsigned int s_epoch = 0;

    // Rows per group: keep one group's input plus the 2*row_bytes of weight/bias inside the 96 MB
    // L2 so the normalize phase re-reads its chunk from L2 and weight/bias stay resident.
    const long long row_bytes = cols * 4;
    long long g = (80LL << 20) / row_bytes - 2;
    if (g < 1) g = 1;
    if (g > LN_MAX_ROWS) g = LN_MAX_ROWS;
    const int grp = (int)g;

    for (int r0 = 0; r0 < rows; r0 += grp) {
        const int rn = (rows - r0 < grp) ? (rows - r0) : grp;
        long long w = (long long)s_capacity / rn;   // whole grid must fit one resident wave
        if (w < 1) w = 1;
        if (w > cap) w = cap;
        if (w > LN_MAX_CHUNKS) w = LN_MAX_CHUNKS;
        const int chunks = (int)w;
        ++s_epoch;
        const dim3 grid((unsigned)chunks, (unsigned)rn);
        layernorm_kernel<<<grid, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                          nvec, chunks, g_part, s_epoch);
    }
}
