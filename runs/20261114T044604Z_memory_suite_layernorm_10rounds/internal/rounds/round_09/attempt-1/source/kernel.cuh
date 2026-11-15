// KernelBench L1 #40 LayerNorm (16 x 4194304 float32). Round 9 rewrite of round 5.
// Missing reuse: the normalize pass now fuses every row of the current row group into a single
// block per column chunk, so each weight/bias float4 is fetched once per group and reused across
// the group's rows (3x fewer weight/bias memory instructions and 3x less L2 read traffic for
// them). The group stays 3 rows (50 MB input + 33.5 MB weight/bias inside the 96 MB L2) so pass 2's
// re-read of the input remains an L2 hit; pass-2 stores stay __stcs and its input loads __ldcs, and
// chunks are walked in reverse so the freshest lines are consumed first.
// Cross-block exchange: exactly one deterministic (sum, sumsq) double partial per (row, chunk) is
// written to L2 by pass 1 and re-reduced in-block by every normalize block -- no global atomics, no
// zeroing launch.
// Exposed load latency: 4 blocks/SM (32 warps/SM) in both passes, 8 independent float4 loads per
// pass-1 iteration (8/4/2/1 cascade), 5 independent loads per fused pass-2 iteration (1 weight +
// 1 bias + one input per row) and 6 for the single-row group; both grids are one full wave.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int LN_THREADS = 256;
constexpr int LN_WARPS = LN_THREADS / 32;
constexpr int LN_MAX_CHUNKS = 640;      // max partials per row
constexpr int LN_MAX_ROWS = 4;          // max rows per launch (a row group)
constexpr int LN_BPSM = 4;              // resident blocks per SM (32 warps/SM)
constexpr int LN_WAVE = 142 * LN_BPSM;  // one full wave of blocks

// Launch-bounds attribute (spelling tolerant).
#if defined(__launch_bounds__)
#define LN_LB(T, B) __launch_bounds__(T, B)
#elif defined(__launch_bounds__)
#define LN_LB(T, B) __launch_bounds__(T, B)
#else
#define LN_LB(T, B)
#endif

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
#pragma unroll
        for (int i = 0; i < LN_WARPS; ++i) {
            S += sh[2 * i];
            Q += sh[2 * i + 1];
        }
    }
    __syncthreads();   // lets the fused normalize pass reuse `sh` for each row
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
// Plain __ldg loads so this group's lines stay resident in L2 for pass 2.
__global__ void LN_LB(LN_THREADS, LN_BPSM)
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

// Normalize body, one block per column chunk for RN rows at once (weight/bias reused RN times).
template <int RN>
__device__ __forceinline__ void ln_norm_body(const float* __restrict__ input,
                                             const float* __restrict__ weight,
                                             const float* __restrict__ bias,
                                             float* __restrict__ output,
                                             int row0, long long cols, long long nvec,
                                             int nchunks, int chunk,
                                             const float m[RN], const float iv[RN]) {
    const int tid = threadIdx.x;
    if (nvec > 0) {
        const long long v0 = nvec * (long long)chunk / nchunks;
        const long long v1 = nvec * (long long)(chunk + 1) / nchunks;
        const float4* __restrict__ wp = reinterpret_cast<const float4*>(weight);
        const float4* __restrict__ bp = reinterpret_cast<const float4*>(bias);
        const long long step = LN_THREADS;
        long long v = v0 + tid;
        if constexpr (RN == 1) {
            // Two positions in flight: 2 input + 2 weight + 2 bias loads issued together.
            for (; v + step < v1; v += 2 * step) {
                const float4 x0 = __ldcs(&ip0[v]);
                const float4 x1 = __ldcs(&ip0[v + step]);
                const float4 w0 = __ldg(&wp[v]);
                const float4 w1 = __ldg(&wp[v + step]);
                const float4 b0 = __ldg(&bp[v]);
                const float4 b1 = __ldg(&bp[v + step]);
                float4 y0, y1;
                ln_apply(x0, w0, b0, m[0], iv[0], y0);
                ln_apply(x1, w1, b1, m[0], iv[0], y1);
                __stcs(&op0[v], y0);
                __stcs(&op0[v + step], y1);
            }
        } else {
            // One weight + one bias float4 per iteration, reused by all RN rows.
            for (; v < v1; v += step) {
                const float4 w = __ldg(&wp[v]);
                const float4 bb = __ldg(&bp[v]);
#pragma unroll
                for (int rl = 0; rl < RN; ++rl) {
                    const long long off = (long long)(row0 + rl) * cols;
                    const float4* __restrict__ ip = reinterpret_cast<const float4*>(input + off);
                    float4* __restrict__ op = reinterpret_cast<float4*>(output + off);
                    float4 y;
                    ln_apply(__ldcs(&ip[v]), w, bb, m[rl], iv[rl], y);
                    __stcs(&op[v], y);
                }
            }
        }
        for (; v < v1; v += step) {
            const float4 w = __ldg(&wp[v]);
            const float4 bb = __ldg(&bp[v]);
#pragma unroll
            for (int rl = 0; rl < RN; ++rl) {
                const long long off = (long long)(row0 + rl) * cols;
                const float4* __restrict__ ip = reinterpret_cast<const float4*>(input + off);
                float4* __restrict__ op = reinterpret_cast<float4*>(output + off);
                float4 y;
                ln_apply(__ldcs(&ip[v]), w, bb, m[rl], iv[rl], y);
                __stcs(&op[v], y);
            }
        }
    } else {
        const long long c0 = cols * (long long)chunk / nchunks;
        const long long c1 = cols * (long long)(chunk + 1) / nchunks;
        for (long long c = c0 + tid; c < c1; c += LN_THREADS) {
            const float w = weight[c];
            const float bb = bias[c];
#pragma unroll
            for (int rl = 0; rl < RN; ++rl) {
                const long long off = (long long)(row0 + rl) * cols;
                output[off + c] = (input[off + c] - m[rl]) * iv[rl] * w + bb;
            }
        }
    }
}

// Pass 2: reduce the group's pass-1 partials -> mean/rstd per row, then normalize one column chunk
// for all rows of the group. blockIdx.x = chunk, walked in reverse so the lines pass 1 touched last
// are consumed first. grid.y == 1 (rows are fused inside the block).
__global__ void LN_LB(LN_THREADS, LN_BPSM)
layernorm_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                 const float* __restrict__ bias, float* __restrict__ output,
                 int row0, int nrows, long long cols, float eps,
                 long long nvec, int nchunks, int pchunks, const double* __restrict__ part) {
    __shared__ double sh[2 * LN_WARPS];
    __shared__ float s_mean[LN_MAX_ROWS], s_inv[LN_MAX_ROWS];
    const int tid = threadIdx.x;
    const int chunk = nchunks - 1 - (int)blockIdx.x;

    // Cross-block exchange: re-reduce this group's partials (they live in L2), one row at a time.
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
    }
    __syncthreads();

    float m[LN_MAX_ROWS], iv[LN_MAX_ROWS];
#pragma unroll
    for (int rl = 0; rl < LN_MAX_ROWS; ++rl) {
        m[rl] = (rl < nrows) ? s_mean[rl] : 0.0f;
        iv[rl] = (rl < nrows) ? s_inv[rl] : 0.0f;
    }

    switch (nrows) {
        case 1: ln_norm_body<1>(input, weight, bias, output, row0, cols, nvec, nchunks, chunk, m, iv); break;
        case 2: ln_norm_body<2>(input, weight, bias, output, row0, cols, nvec, nchunks, chunk, m, iv); break;
        case 3: ln_norm_body<3>(input, weight, bias, output, row0, cols, nvec, nchunks, chunk, m, iv); break;
        default: ln_norm_body<4>(input, weight, bias, output, row0, cols, nvec, nchunks, chunk, m, iv); break;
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
    // slice of the 96 MB L2 so pass 2's re-read of the input is an L2 hit (canonical: 3 rows).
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
        // Pass 2: rows fused, so one full wave of column chunks for the whole group.
        long long w2 = LN_WAVE;
        if (w2 > cap) w2 = cap;
        if (w2 > LN_MAX_CHUNKS) w2 = LN_MAX_CHUNKS;
        const int nchunks = (int)w2;

        const dim3 g1((unsigned)pchunks, (unsigned)rn);
        const dim3 g2((unsigned)nchunks, 1u);
        layernorm_partial_kernel<<<g1, LN_THREADS, 0, stream>>>(input, r0, rn, cols, nvec, pchunks, g_part);
        layernorm_kernel<<<g2, LN_THREADS, 0, stream>>>(input, weight, bias, output, r0, rn, cols, eps,
                                                        nvec, nchunks, pchunks, g_part);
    }
}
