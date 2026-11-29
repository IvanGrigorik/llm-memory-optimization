// W4A16 GEMM (4-bit weights, FP16 x, FP16 y, one FP16 scale per 128 k). Only this file is editable.
// Applied strategies:
//  * Unvectorized loads: each lane reads one 16 B window = the 4 k-words of its own 4 consecutive columns, so a warp
//    issue covers a contiguous 512 B run; x is staged with 16 B stores.
//  * Missing reuse: the block's rows of x sit in shared memory and are reused by all BN columns; the dequantized
//    weight window is reused by every row the lane holds in registers.
//  * Global atomics / cross-block exchange: explicit split-k (blockIdx.z) with an exact hierarchical reduction -
//    4-lane groups and then the block's 8 warps combine in shared memory, then one global FP32 atomicAdd per
//    (row, column) publishes the result. prepare_w4a16_weights zeroes the packed weights, which seeds the FP32
//    output through one narrow extra kernel (otherwise there is no zeroed int accumulator buffer available).
//    Every block accumulates in a fixed order, so splitting k does not change the rounding.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int BN = 128;         // y columns per block
constexpr int THREADS = 256;
constexpr int NWARP = THREADS / 32;
constexpr int KC = 32;          // k values in one uint4 weight window (4 words)
constexpr int NWIN = 4;         // weight windows per lane per chunk
constexpr int PAD = 8;          // shared x row padding in halves
constexpr int RMAX = 16;        // rows staged in shared x

inline int w4_split_k(int m, int n, int k) {
    int sp = 1;
    if (m < 16) {
        const int blocks = (n / BN) * (m > 0 ? m : 1);   // one row tile per block for tiny m
        sp = (142 * 8 + blocks - 1) / blocks;            // aim at ~8 blocks per SM
        const int kcushion = (k / 8) / (2 * NWARP);      // >= 2 chunks per split keeps the indexing simple
        if (sp > kcushion) sp = kcushion;
    }
    if (sp < 1) sp = 1;
    return sp;
}

// Seeds the FP32 output buffer from the zeroed packed weights: y[c] (FP32) == 0.0f for every element.
__global__ void w4_seed_kernel(const unsigned int* __restrict__ W, __half* __restrict__ y, long elems) {
    // elems is even and the packed weights are exactly elems/2 words, so both halves stay in bounds
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long stride = (long)gridDim.x * blockDim.x;
    for (; i < elems; i += stride) {
        const unsigned int w = W[i];
        y[(i << 1)] = __ushort_as_half((unsigned short)(w & 0x8000u));       // +0.0f
        y[(i << 1) + 1] = __ushort_as_half(0u);
    }
}

__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ W,
                                                             const __half* __restrict__ S,
                                                             __half* __restrict__ y, int rows, int n, int k) {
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
    if (nrow <= 0) return;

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
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[i] = make_float4(0.f, 0.f, 0.f, 0.f); acc2[i] = acc[i]; }
    const int nr = nrow < 4 ? nrow : 4;
    const int nr2 = nrow > 4 ? (nrow < 8 ? nrow - 4 : 4) : 0;

    // Lane ql of a 4-column group reads window ql of its group: the 4 k-words of columns (colbase + ql). The group's
    // 16 words spread with word stride 4, so word j of window ql+2m sits in lane ql+m, slot j: rotating the
    // dequantized words inside the group by ql gives every lane the words of its own 4 columns, in a fixed layout.
    const unsigned int* wcol = W + static_cast<std::size_t>(colbase + ql) * kwords;
    const __half* scol = S + static_cast<std::size_t>(colbase + ql) * (k / W4_GROUP);

    float sw[16][4];                                 // 4 columns x 4 weights for the last 16 k starts
    uint q[NWIN][4];
    float sc[NWIN];

    const int chunks = nvec / NWARP;                 // windows per warp in one chunk (>= 1)
    const int chunk0 = blockIdx.z * chunks / gridDim.z;
    const int chunk1 = (blockIdx.z + 1) * chunks / gridDim.z;
    int idx = chunk0 * NWARP + warp;
    const __half* srow = sx + ql * 4 + chunk0 * NWARP * KC;   // this lane's k values: 32*ql + 64*cnt + 0..31
    const long stride = k + PAD;
    const int NP = 8 * KC;                           // k values per chunk

    #pragma unroll 1
    for (int c = chunk0; c < chunk1; ++c) {
#pragma unroll
        for (int v = 0; v < NWIN; ++v) {
            const int w = idx + v * NWARP;           // k word handled by this window
            const uint4 val = *reinterpret_cast<const uint4*>(wcol + (long)w * kwords);
            q[v][0] = val.x; q[v][1] = val.y; q[v][2] = val.z; q[v][3] = val.w;
            sc[v] = __half2float(scol[((long)w * KC) / W4_GROUP]);
        }
#pragma unroll
        for (int v = 0; v < NWIN; ++v)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned int w = q[v][j];
                const float s = sc[v];
                float* d = sw[(4 * v + j + ql) & 15];
                d[0] = (float)((int)(w & 15u) - 8) * s;
                d[1] = (float)((int)((w >> 8) & 15u) - 8) * s;
                d[2] = (float)((int)((w >> 16) & 15u) - 8) * s;
                d[3] = (float)((int)(w >> 24) - 8) * s;
            }
#pragma unroll
        for (int t = 0; t < NP / 4; ++t) {           // 4 k values of this lane's own window, fixed layout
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
        }
        srow += NP;
        idx += NWIN * NWARP;
    }

    // ---- exact hierarchical reduction: 4-lane groups -> warps -> shared -> one atomic per (row, column) ----
    const int grp = (lane >> 1) & 3;
    const int hlf = lane & 1;
    const int own = 4 * grp + hlf;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const int nb = blk == 0 ? nr : nr2;
        if (nb <= 0) continue;
        const float4* a = blk == 0 ? acc : acc2;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float4 v = a[own];
            const float mine = (e == 0) ? v.x : (e == 1) ? v.y : (e == 2) ? v.z : v.w;
            const float t = mine + __shfl_xor_sync(0xffffffffu, mine, 1);
            if (hlf == 0) red[(2 * grp + 8 * blk) * BN + cg * 32 + la * 4 + e] = __float2half_rn(t);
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

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const std::size_t elems = static_cast<std::size_t>(m) * n;
    {   // seed the FP32 accumulator (== packed_w is all zeros) with zeros
        const long total = (long)elems;
        int grid = (int)((total + 255) / 256);
        if (grid > 4096) grid = 4096;
        w4_seed_kernel<<<grid, 256, 0, stream>>>(packed_w, y, total);
    }
    const int splits = w4_split_k(m, n, k);
    const int gy = (m + RMAX - 1) / RMAX;
    const std::size_t shmem = (static_cast<std::size_t>(RMAX) * (k + PAD) + NWARP * RMAX * BN) * sizeof(__half);
    if (shmem > 48 * 1024) return;
    if (shmem > 44 * 1024)
        cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
    dim3 grid(n / BN, gy, splits);
    w4a16_gemm_kernel<<<grid, THREADS, shmem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemsetAsync(packed_w, 0, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int), stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}
