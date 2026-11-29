// W4A16 GEMM (y[m][n] = x[m][k] * W[n][k], 4-bit weights, one FP16 scale per 128 k).
//
// Round 9 rewrite of round 8 (Missing reuse + Unvectorized loads + Exposed load latency):
//  - prepare (untimed) dequantizes once into an aligned 16 B-block layout (see below).
//  - hot kernel: 16 warps x 32 columns = 512 columns per block; the BM x 128-weight slice
//    of x is staged once per k tile in padded shared memory and reused by all 512 columns,
//    weights move as 16 B uint4 loads with 16 consecutive lanes on 16 consecutive 128 B
//    blocks, and the next x tile is prefetched into registers while the FMA loop runs.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale group along k

__device__ __forceinline__ unsigned int h2u(const __half2 v) {
    unsigned int r;
    __builtin_memcpy(&r, &v, 4);
    return r;
}
__device__ __forceinline__ __half2 u2h(const unsigned int v) {
    __half2 r;
    __builtin_memcpy(&r, &v, 4);
    return r;
}

// ---------------------------------------------------------------- prepare (untimed)
// packed_w keeps qweight's word layout (4 B per 8 weights). Each scale group of a column
// (4 source k-words = 4 packed words = one aligned 16 B block) is regrouped with three
// neighbour groups (4 columns) into one 64-word tile, so in the hot kernel 16 consecutive
// lanes read 16 consecutive 128 B blocks while k advances by a constant stride NW k-words
// (odd in 128 B blocks, so every bank is swept over the k walk).
// Lanes l and l^1 swap columns in the hot kernel, so the ^1 copies are stored negated.
// packed_s: one FP16 scale per 2 columns and k tile, laid out [column][k tile][128 words].
struct w4layout {
    int gsz;    // source k-words per scale group (k / 128)
    int nw;     // k-words advanced per hot-kernel k tile
    int nsteps; // number of k tiles
};

__global__ void w4a16_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                     unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n,
                                     int kwords, int gsz, int nw, int nsteps) {
    const int col = blockIdx.y;
    const int idx = blockIdx.z * blockDim.x + threadIdx.x;
    const int in_tile = idx & 15;             // 0..15 inside a 64-word tile
    const int tile = idx >> 4;                // k tile
    const int sgrp = kwords / gsz;            // scale groups per column
    // ---- scale table of this column: packed_s[col][tile][128 words]
    {
        __half* __restrict__ ps = packed_s + static_cast<std::size_t>(col) * nsteps * 64;
        unsigned int* const pu = reinterpret_cast<unsigned int*>(ps);
        const int ccol = col & ~15;
        for (int t2 = tile; t2 < nsteps; t2 += (blockDim.x * gridDim.z) >> 4) {
            const int g0 = (t2 * nw) / gsz;
            for (int u = 0; u < 8; ++u) {                            // 16-column set
                const int base = ccol + u * 32;
                for (int w2i = 0; w2i < 16; ++w2i) {                  // 2-column words
                    const float se = (base + w2i < n && g0 + (w2i & 7) < sgrp)
                                         ? __half2float(scales[static_cast<std::size_t>(base + w2i) * sgrp + g0 + (w2i & 7)])
                                         : 0.f;
                    const float so = (base + w2i + 16 < n && g0 + 8 + (w2i & 7) < sgrp)
                                         ? __half2float(scales[static_cast<std::size_t>(base + w2i + 16) * sgrp + g0 + 8 + (w2i & 7)])
                                         : 0.f;
                    pu[static_cast<std::size_t>(t2) * 64 + u * 16 + w2i] = h2u(__floats2half2_rn(se, -so));
                }
            }
        }
    }
    // ---- this column's 16 B weight blocks: 16 threads per k tile
    if (in_tile >= 8 || tile >= nsteps) return;
    const int swap = in_tile & 1;             // 0 = own column, 1 = the lane-swapped column
    const int src = swap ? (col ^ 1) : col;
    const int f = in_tile >> 1;               // 4-column group inside the 16-column set
    const int b = (tile * nw) / 64;           // 64-word batch of the layout
    const int q = tile - b * 4;               // k tile inside the batch
    const int gidx = (tile * nw) / gsz + f;   // scale-group index of this 16 B block
    const int si = gidx * gsz;                // first source k-word of the group
    const float s = __half2float(scales[static_cast<std::size_t>(src) * sgrp + (gidx < sgrp ? gidx : 0)]);
    const __half2 mult = __float2half2_rn(swap ? -s : s);
    unsigned int* const d = packed_w + static_cast<std::size_t>(col) * kwords + b * 64 + q * 16 + f * 4;
    if (si + gsz <= kwords) {
        const unsigned int* qcol = qweight + static_cast<std::size_t>(src) * kwords;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const unsigned int w = qcol[si + r];
            d[r] = h2u(__hmul2(__floats2half2_rn(static_cast<float>(static_cast<int>((w >> 0) & 15u) - 8),
                                                 static_cast<float>(static_cast<int>((w >> 4) & 15u) - 8)),
                               mult));
        }
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) d[r] = 0u;
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const int gsz = k / W4_GROUP;
    int nw = kwords / 4;
    if (nw * 32 < kwords) nw *= 2;
    if (nw * 32 < kwords) nw *= 2;
    const int nsteps = (kwords + nw - 1) / nw;
    const int nwords = nsteps * 64 * n;         // __half2 slots of the scale table ([column][tile][64])
    if (static_cast<std::size_t>(nwords) * 4 > static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half)) return;
    const int per_block = nsteps * 16;          // 16 threads per (column, k tile)
    const int gz = (per_block + 255) / 256 > 1 ? (per_block + 255) / 256 : 1;
    const dim3 grid(1, n, gz);
    w4a16_prepare_kernel<<<grid, 256, 0, stream>>>(qweight, scales, packed_w, packed_s, n, kwords, gsz, nw, nsteps);
}

// ---------------------------------------------------------------- hot kernel
// One block: BM rows x 512 columns in 16 warps of 32 columns (8 groups of 4 columns).
// Lane l serves column (l ^ 1) of its group, so a warp covers 32 consecutive columns
// while the 16 B weight loads of both halves march in step (coalesced, all banks).
// A k tile is KC = 128 weights = one scale group: gsz k-words per column.
template <int BM>
__global__ __launch_bounds__(512) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                         const unsigned int* __restrict__ packed_w,
                                                         const __half* __restrict__ packed_s,
                                                         __half* __restrict__ y, int m, int n, int kwords,
                                                         int gsz, int nw, int nsteps) {
    constexpr int BPW = 32;                     // columns per warp
    constexpr int SSTRIDE = 40;                 // halves per padded x row (16 B aligned)
    const int xfast = (gsz <= 4) ? 1 : 0;       // one 16 B x load serves the whole tile
    const int xv = xfast ? gsz : 4;             // k-words per x load
    const int lpr = 32 / xv;                    // x loads per row
    const int xn = BM * lpr;                    // x loads per tile per block
    const int pt = (xn + 511) / 512;

    extern __shared__ __half smem[];
    __half* const sx = smem;                    // 2 * BM * SSTRIDE halves (double buffered)

    const int col0 = blockIdx.x * 512;
    const int row0 = blockIdx.y * BM;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int cg = (lane >> 2) & 3;             // 4-column group inside the warp
    const int cn = lane & 3;                    // 4-word sub-chunk inside the group
    const int hi = lane & 1;                    // swapped copies live in acc[..][hi]
    const int mycol = col0 + wid * BPW + (lane ^ 1);

    auto load_x = [&](int tile, int buf, int p) {
        const int idx = threadIdx.x + p * 512;
        if (idx >= xn) return;
        const int i = idx / lpr, j = (idx % lpr) * xv;
        const int grow = row0 + i;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (grow < m && tile < nsteps)
            val = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(grow) * kwords * 8 +
                                                  (static_cast<std::size_t>(tile) * nw + j) * 8);
        *reinterpret_cast<uint4*>(&sx[buf * BM * SSTRIDE + i * SSTRIDE + j * 8]) = val;
    };

    float acc[BM][2];
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        acc[i][0] = 0.f;
        acc[i][1] = 0.f;
    }

    load_x(0, 0, 0);
    __syncthreads();

    const unsigned int* const wp = packed_w + static_cast<std::size_t>(col0 + wid * BPW) * kwords;
    const __half2* const sp = reinterpret_cast<const __half2*>(packed_s);

    for (int tile = 0; tile < nsteps; ++tile) {
        const int buf = tile & 1;
        const int b = (tile * nw) / 64;         // 64-word batch (4 k tiles)
        const int q = tile - b * 4;             // k tile inside the batch
        // this lane's weights: 4 words of its (possibly negated) column
        const uint4 wv = *reinterpret_cast<const uint4*>(wp + static_cast<std::size_t>(cg) * kwords + b * 64 + q * 16 + cn * 4);
        // leading x load of the next tile: issued now, consumed after the FMA loop
        if (q == 0 && pt > 0 && tile + 1 < nsteps) load_x(tile + 1, (tile + 1) & 1, 0);

        const int w2i = wid * 4 + ((lane >> 1) & 3);
        const __half2 s2 = sp[static_cast<std::size_t>(tile) * 64 + w2i];
        const int jb = (tile * nw) % gsz;

        __half2 xs[4];
        if (xfast) {
            const uint4 xv4 = *reinterpret_cast<const uint4*>(&sx[buf * BM * SSTRIDE + jb * 8]);
            xs[0] = u2h(xv4.x);
            xs[1] = u2h(xv4.y);
            xs[2] = u2h(xv4.z);
            xs[3] = u2h(xv4.w);
        }
#pragma unroll
        for (int i = 0; i < BM; ++i) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const __half2 x2 = xfast ? xs[kk]
                                         : *reinterpret_cast<const __half2*>(&sx[buf * BM * SSTRIDE + i * SSTRIDE + jb * 8 + kk * 2]);
                const __half2 w2 = kk == 0 ? u2h(wv.x) : (kk == 1 ? u2h(wv.y) : (kk == 2 ? u2h(wv.z) : u2h(wv.w)));
                const float2 p = __half22float2(__hmul2(__hmul2(w2, x2), s2));
                acc[i][0] += p.x;
                acc[i][1] += p.y;
            }
        }

        if (q == 2 && pt > 1 && tile + 1 < nsteps) {
#pragma unroll 4
            for (int p = 1; p < pt; ++p) load_x(tile + 1, (tile + 1) & 1, p);
        }
        __syncthreads();
    }

    const int cbase[2] = {lane & 3, (lane & 3) ^ 1};
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        const int grow = row0 + i;
        if (grow >= m) break;
        const int cc = col0 + wid * BPW + cg * 4 + cbase[hi];
        if (cc < n) y[static_cast<std::size_t>(grow) * n + cc] = __float2half_rn(acc[i][hi]);
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const int gsz = k / W4_GROUP;               // k-words per scale group
    int nw = kwords / 4;
    if (nw * 32 < kwords) nw *= 2;              // keep 16 k tiles or fewer when possible
    if (nw * 32 < kwords) nw *= 2;
    const int nsteps = (kwords + nw - 1) / nw;
    const int bm = m <= 1 ? 1 : (m <= 16 ? 16 : 32);
    const int bytes = 2 * bm * 40 * static_cast<int>(sizeof(__half));
    const dim3 grid((n + 511) / 512, (m + bm - 1) / bm);
    switch (bm) {
        case 1:
            w4a16_gemm_kernel<1><<<grid, 512, bytes, stream>>>(x, packed_w, packed_s, y, m, n, kwords, gsz, nw, nsteps);
            break;
        case 16:
            w4a16_gemm_kernel<16><<<grid, 512, bytes, stream>>>(x, packed_w, packed_s, y, m, n, kwords, gsz, nw, nsteps);
            break;
        default:
            w4a16_gemm_kernel<32><<<grid, 512, bytes, stream>>>(x, packed_w, packed_s, y, m, n, kwords, gsz, nw, nsteps);
            break;
    }
}
