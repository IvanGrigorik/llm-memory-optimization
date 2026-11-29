// W4A16 GEMM (4-bit weights, FP16 x, FP16 y, one FP16 scale per 128 k). Only this file is editable.
// Built on the seed with three strategies:
//  * Unvectorized loads: every weight fetch is a 16 B uint4 (4 consecutive k-words of one column) and x is staged
//    with 16 B stores, so an inner-loop warp issue covers 512 B of contiguous weights (no scalar 4 B LDG).
//  * Missing reuse: the block's rows of x are staged once into shared memory and reused by all BN columns; each
//    16 B weight window feeds the 4 output columns held by the lane.
//  * Global atomics / cross-block exchange: explicit split-k (blockIdx.z) plus an exact hierarchical reduction -
//    4-lane groups and then the block's warps combine in shared memory, and one global FP32 atomicAdd per
//    (row, column) publishes the result. Every partial is an exact FP32 sum, so the single final FP16 rounding is
//    order independent; accumulation is never done in FP16 along k. The output is zeroed by a tiny clear kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int BN = 128;         // y columns per block
constexpr int THREADS = 256;
constexpr int NWARP = THREADS / 32;
constexpr int KC = 32;          // k values (== 4 words) per uint4 weight window
constexpr int NWIN = 4;         // weight windows per lane per chunk
constexpr int PAD = 8;          // shared x row padding in halves
constexpr int RMAX = 16;        // rows staged in shared x

inline int w4_split_k(int m, int n, int k) {
    int sp = 1;
    if (m < 16) {
        int blocks = (n / BN) * (m > 0 ? m : 1);         // one row tile per block for tiny m
        sp = (142 * 8 + blocks - 1) / blocks;            // aim at ~8 blocks per SM
        const int kcushion = k / (3 * 8 * KC);
        if (sp > kcushion) sp = kcushion;
    }
    if (sp < 1) sp = 1;
    return sp;
}

inline void clear_y(__half* y, std::size_t elems, cudaStream_t stream) {
    if (stream) cudaMemsetAsync(y, 0, elems * sizeof(__half), stream);
    else cudaMemset(y, 0, elems * sizeof(__half));
}

// One block covers BN columns, up to RMAX rows of y and one split (-k slice) of the k loop.
__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ W,
                                                             const __half* __restrict__ S,
                                                             __half* __restrict__ y, int rows, int n, int k,
                                                             int splits) {
    extern __shared__ __half smem[];
    __half* sx = smem;                                // RMAX x (k + PAD) rows of x, reused by every column
    __half* red = smem + RMAX * (k + PAD);            // per-warp partials before the atomic publish

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cg = lane >> 3;                        // 4 column groups of 32 columns
    const int la = lane & 7;                         // 8 lanes per group, 4 columns each
    const int ql = lane & 3;                         // window index of this lane inside its 4-column group
    const int kwords = k >> 3;                       // uint32 words per column (multiple of 4)
    const int nvec = k >> 5;                         // 16 B windows per column (multiple of 4)
    const int colbase = blockIdx.x * BN + cg * 32 + la * 4;   // 4 consecutive columns, multiple of 4
    const int r0 = blockIdx.y * RMAX;                // first row of this block
    const int nrow = rows - r0 < RMAX ? rows - r0 : RMAX;     // rows actually needed

    {   // stage x once, 16 B per store
        const int vpr = k >> 3;                      // uint4 per x row
        for (int v = tid; v < nrow * vpr; v += THREADS) {
            const int r = v / vpr, kk = (v - r * vpr) << 3;
            const uint4 val = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(r0 + r) * k + kk);
            *reinterpret_cast<uint4*>(&sx[r * (k + PAD) + kk]) = val;
        }
    }

    float4 acc[4];                                   // 4 columns x 4 rows (rows 0..3)
    float4 acc2[4];                                  // rows 4..7
    float4 acc3[4];                                  // rows 8..11
    float4 acc4[4];                                  // rows 12..15
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = make_float4(0.f, 0.f, 0.f, 0.f); acc2[i] = acc[i]; acc3[i] = acc[i]; acc4[i] = acc[i];
    }
    const int nr = nrow < 4 ? nrow : 4;
    const int nr2 = nrow > 4 ? (nrow < 8 ? nrow - 4 : 4) : 0;
    const int nr3 = nrow > 8 ? (nrow < 12 ? nrow - 8 : 4) : 0;
    const int nr4 = nrow > 12 ? (nrow < 16 ? nrow - 12 : 4) : 0;

    // Lane ql always reads window (colbase + ql) of its group of 4 columns; the four lanes of the group hold columns
    // (4e .. 4e+3). The broadcast rotation then puts group column j in lane (j + ql) % 4 at every step, so the
    // accumulator layout never changes between steps. Lane's k values are 32*ep + 64*cnt + 0..31.
    const unsigned int* wcol = W + static_cast<std::size_t>(colbase + ql) * kwords + ql;
    const __half* scol = S + static_cast<std::size_t>(colbase + ql) * (k / W4_GROUP);
    const int ep = ql % 2;

    float sw[16][4];                                 // 4 columns x 4 weights for the last 16 k starts
    uint q[NWIN][4];
    float sc[NWIN];

    const int chunks = nvec / NWARP;                 // windows per warp in one chunk (>= 1)
    const int chunk0 = blockIdx.z * chunks / splits; // this split's slice of k
    const int chunk1 = (blockIdx.z + 1) * chunks / splits;
    int idx = chunk0 * NWARP + warp;
    const __half* srow = sx + ep * KC + ql * 4 + chunk0 * NWARP * KC;
    const int NP = 8 * KC;                           // k values per chunk
    const long stride = k + PAD;

    #pragma unroll 1
    for (int c = chunk0; c < chunk1; ++c) {
#pragma unroll
        for (int v = 0; v < NWIN; ++v) {
            const int off = (idx + v * NWARP) * 4 + ep;
            const uint4 w = *reinterpret_cast<const uint4*>(wcol + (long)off * kwords);
            q[v][0] = w.x; q[v][1] = w.y; q[v][2] = w.z; q[v][3] = w.w;
            sc[v] = __half2float(scol[(off * KC) / W4_GROUP]);
        }
#pragma unroll
        for (int v = 0; v < NWIN; ++v)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned int w = q[v][j];
                const float s = sc[v];
                float* d = sw[(4 * v + j) & 15];
                d[0] = (float)((int)(w & 15u) - 8) * s;
                d[1] = (float)((int)((w >> 8) & 15u) - 8) * s;
                d[2] = (float)((int)((w >> 16) & 15u) - 8) * s;
                d[3] = (float)((int)(w >> 24) - 8) * s;
            }
#pragma unroll
        for (int t = 0; t < NP / 4; ++t) {           // 4 k values per step, one window, fixed lane layout
            const float4 wv = *reinterpret_cast<const float4*>(&sw[(4 * t + ql) & 15][0]);
            const __half* s = srow + 4 * t;
            float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(s));
            float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(s + 2));
            if (nr > 0) {
                acc[0].x += wv.x * h0.x;
                acc[0].y += wv.y * h0.y;
                acc[0].z += wv.z * h1.x;
                acc[0].w += wv.w * h1.y;
            }
            if (nr2 > 0) {
                float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(s + stride));
                float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(s + stride + 2));
                acc2[0].x += wv.x * g0.x;
                acc2[0].y += wv.y * g0.y;
                acc2[0].z += wv.z * g1.x;
                acc2[0].w += wv.w * g1.y;
            }
            if (nr3 > 0) {
                float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(s + 2 * stride));
                float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(s + 2 * stride + 2));
                acc3[0].x += wv.x * g0.x;
                acc3[0].y += wv.y * g0.y;
                acc3[0].z += wv.z * g1.x;
                acc3[0].w += wv.w * g1.y;
            }
            if (nr4 > 0) {
                float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(s + 3 * stride));
                float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(s + 3 * stride + 2));
                acc4[0].x += wv.x * g0.x;
                acc4[0].y += wv.y * g0.y;
                acc4[0].z += wv.z * g1.x;
                acc4[0].w += wv.w * g1.y;
            }
        }
        srow += NP;
        idx += NWIN * NWARP;
    }

    // ---- exact reduction: 4-lane groups -> warps -> shared -> one atomic per (row, column) ----
    const int grp = (lane >> 1) & 3;
    const int hlf = lane & 1;
    const int own = 4 * grp + hlf;
    const int ccol = cg * 32 + la * 4;
    const float4* all[4] = {acc, acc2, acc3, acc4};
    const int nrs[4] = {nr, nr2, nr3, nr4};
#pragma unroll
    for (int block = 0; block < 4; ++block) {
        if (nrs[block] <= 0) continue;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float4 v = all[block][own];
            const float mine = (e == 0) ? v.x : (e == 1) ? v.y : (e == 2) ? v.z : v.w;
            const float t = mine + __shfl_xor_sync(0xffffffffu, mine, 1);
            if (hlf == 0) red[(2 * grp + block * 8) * BN + ccol + e] = __float2half_rn(t);
        }
    }
    __syncthreads();

    if (warp == 0) {
        for (int i = lane; i < nrow * BN; i += 32) {
            const int r = i / BN, cc = i - r * BN;
            float s = 0.f;
#pragma unroll
            for (int w = 1; w < NWARP; ++w) s += __half2float(red[(w * BN) + r * BN + cc]);
            if (s == 0.f) continue;
            atomicAdd(reinterpret_cast<float*>(y) + static_cast<std::size_t>(r0 + r) * n + blockIdx.x * BN + cc, s);
        }
    }
}

inline int w4_launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                                int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    clear_y(y, static_cast<std::size_t>(m) * n, stream);
    const int splits = w4_split_k(m, n, k);
    const int gy = (m + RMAX - 1) / RMAX;
    const std::size_t shmem = (static_cast<std::size_t>(RMAX) * (k + PAD) + NWARP * RMAX * BN) * sizeof(__half);
    if (shmem > 48 * 1024) return 1;
    if (48 * 1024 >= shmem) {
        cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
    }
    dim3 grid(n / BN, gy, splits);
    w4a16_gemm_kernel<<<grid, THREADS, shmem, stream>>>(x, packed_w, packed_s, y, m, n, k, splits);
    return 0;
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    (void)w4_launch_w4a16_gemm(x, packed_w, packed_s, y, m, n, k, stream);
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    if (stream) {
        cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                        cudaMemcpyDeviceToDevice, stream);
    } else {
        cudaMemcpy(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                   cudaMemcpyDeviceToDevice);
        cudaMemcpy(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                   cudaMemcpyDeviceToDevice);
    }
}
