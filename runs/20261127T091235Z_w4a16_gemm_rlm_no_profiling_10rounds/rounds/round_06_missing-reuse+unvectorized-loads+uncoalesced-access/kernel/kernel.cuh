// W4A16 GEMM (4-bit weights, FP16 x, FP16 y, one FP16 scale per 128 k). Only this file is editable.
// Round 6 repair 3 (built on round 0): Missing reuse + Unvectorized loads + Uncoalesced access.
//
// FIX: packed_w was previously reinterpreted as uint4[col*kw4 + u], i.e. 16 B per (col, k-window),
// which is 4x the buffer (n*k/8 uint32 = 4 B per 8 weights). It now keeps qweight's exact word
// layout: packed_w[col*kwords + w] is the 8 dequantized weights k = 8w..8w+7 as four half2 slots
//
//     .x = (8w+0, 8w+1)   .y = (8w+2, 8w+3)   .z = (8w+4, 8w+5)   .w = (8w+6, 8w+7)
//
// each already multiplied by its scale group factor ((nibble-8) * 2^-e is exact in FP16) and read
// with aligned 16 B int4 loads of four consecutive words. Total bytes per column row = 4*kwords,
// exactly the buffer, and every access is in bounds.
//
// HOT KERNEL: BM = 4 rows, BN = 128 columns per block, 256 threads, BK = 64 k per tile (8 words).
//   * missing reuse: the 4x64 halves of the x tile are staged once in padded shared memory and
//     reused by all 128 columns of the block.
//   * unvectorized loads: one aligned 16 B int4 fetch (four packed words) per column per 32 k
//     values, 16 B x staging; slot selection is index arithmetic, no branches in the k loop.
//   * uncoalesced access: lane -> column, so consecutive lanes own consecutive columns and a
//     warp's 16 B fetch is one contiguous 512 B run.
// Threads: warp w covers columns blockIdx.x*128 + (w&3)*32 + lane; (w>>2) selects the row pair
// (rows 2d, 2d+1), rows 2d uses slots .x/.z of a word and row 2d+1 uses .y/.w, so one fetch feeds
// both rows. 2 columns x 2 rows = 4 FP32 accumulators per thread, exact FP32 sums.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int W4_WORD = 8;     // weights per packed uint32
constexpr int W4_BO = 128;     // columns per block
constexpr int W4_BK = 64;      // k values per tile (= 8 words = 2 int4 windows)
constexpr int W4_BM = 4;       // rows per block

__device__ __forceinline__ unsigned int h2u(__half2 h) {
    union { __half2 h; unsigned int u; } c;
    c.h = h;
    return c.u;
}

__global__ void w4_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  uint4* __restrict__ packed_w, int n, int kwords) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;   // one int4 = four words
    const int col = blockIdx.y;
    if (u >= (kwords >> 2) || col >= n) return;
    const int kgrp = kwords * W4_WORD / W4_GROUP;
    uint4 v;
    unsigned int* o = reinterpret_cast<unsigned int*>(&v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int word = 4 * u + j;
        const float s = __half2float(scales[(std::size_t)col * kgrp + (word * W4_WORD / W4_GROUP)]);
        const unsigned int q = qweight[(std::size_t)col * kwords + word];
        o[j] = h2u(__floats2half2_rn((float)((int)(q & 15u) - 8) * s, (float)((int)((q >> 4) & 15u) - 8) * s));
    }
    packed_w[(std::size_t)col * (kwords >> 2) + u] = v;   // in bounds: 16 B per 4 words
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kwords = k / W4_WORD;
    dim3 block(64);
    dim3 grid(((kwords >> 2) + block.x - 1) / block.x, n);
    w4_prepare_kernel<<<grid, block, 0, stream>>>(qweight, scales, reinterpret_cast<uint4*>(packed_w), n, kwords);
    (void)packed_s;
}

// Half2 slot of word w: .x = k (8w, 8w+1), .y = (8w+2, 8w+3), .z = (8w+4, 8w+5), .w = (8w+6, 8w+7).
// ---------------------------------------------------------------- main kernel
__global__ void __launch_bounds__(256) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                         const uint4* __restrict__ pw, __half* __restrict__ y,
                                                         int m, int n, int k) {
    __shared__ __half sx[W4_BM][W4_BK + 8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int d = warp >> 2;                               // row pair: rows 2d, 2d+1
    const int j0 = (warp & 1) * 4;                         // first word of the tile this warp eats
    const int col0 = blockIdx.x * W4_BO + (warp & 3) * 32 + lane;
    const int row0 = blockIdx.y * W4_BM;
    const int nrow = min(W4_BM, m - row0);
    const int kwd4 = k >> 5;                               // int4 windows per column row

    float a0[2], a1[2];                                    // [row of the pair] x 2 columns
    #pragma unroll
    for (int j = 0; j < 2; ++j) { a0[j] = 0.f; a1[j] = 0.f; }

    const uint4* wp0 = pw + (std::size_t)col0 * kwd4;
    const uint4* wp1 = pw + (std::size_t)(col0 + 32) * kwd4;

    const int srow = lane >> 3, skk = (lane & 7) * 8;

    for (int t = 0; t < k / W4_BK; ++t) {
        if (tid < 32) {                                    // stage BM x BK halves with 16 B loads
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (srow < nrow) v = *reinterpret_cast<const uint4*>(x + (std::size_t)(row0 + srow) * k + t * W4_BK + skk);
            *reinterpret_cast<uint4*>(&sx[srow][skk]) = v;
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = j0 + j;                          // word inside the tile
            const uint4 W0 = wp0[t * 2 + (w >> 2)];         // 16 B window = four words (aligned)
            const uint4 W1 = wp1[t * 2 + (w >> 2)];
            const unsigned int c0 = *((const unsigned int*)&W0 + (w & 3));
            const unsigned int c1 = *((const unsigned int*)&W1 + (w & 3));
            const __half2 v0 = *reinterpret_cast<const __half2*>(&c0);
            const __half2 v1 = *reinterpret_cast<const __half2*>(&c1);
            const __half2 xa = *reinterpret_cast<const __half2*>(&sx[2 * d][4 * w]);
            const __half2 xz = *reinterpret_cast<const __half2*>(&sx[2 * d][4 * w + 4]);
            const __half2 ya = *reinterpret_cast<const __half2*>(&sx[2 * d + 1][4 * w]);
            const __half2 yz = *reinterpret_cast<const __half2*>(&sx[2 * d + 1][4 * w + 4]);
            a0[0] = fmaf(__low2float(xa), __low2float(v0), a0[0]);
            a1[0] = fmaf(__low2float(xa), __low2float(v1), a1[0]);
            a0[0] = fmaf(__high2float(xa), __high2float(v0), a0[0]);
            a1[0] = fmaf(__high2float(xa), __high2float(v1), a1[0]);
            a0[0] = fmaf(__low2float(xz), __low2float(v0), a0[0]);
            a1[0] = fmaf(__low2float(xz), __low2float(v1), a1[0]);
            a0[0] = fmaf(__high2float(xz), __high2float(v0), a0[0]);
            a1[0] = fmaf(__high2float(xz), __high2float(v1), a1[0]);
            a0[1] = fmaf(__low2float(ya), __low2float(v0), a0[1]);
            a1[1] = fmaf(__low2float(ya), __low2float(v1), a1[1]);
            a0[1] = fmaf(__high2float(ya), __high2float(v0), a0[1]);
            a1[1] = fmaf(__high2float(ya), __high2float(v1), a1[1]);
            a0[1] = fmaf(__low2float(yz), __low2float(v0), a0[1]);
            a1[1] = fmaf(__low2float(yz), __low2float(v1), a1[1]);
            a0[1] = fmaf(__high2float(yz), __high2float(v0), a0[1]);
            a1[1] = fmaf(__high2float(yz), __high2float(v1), a1[1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int r = row0 + 2 * d + pr;
        if (r < m) {
            __half* out = y + (std::size_t)r * n;
            out[col0] = __float2half_rn(a0[pr]);
            out[col0 + 32] = __float2half_rn(a1[pr]);
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const uint4* pw = reinterpret_cast<const uint4*>(packed_w);
    dim3 grid((n + W4_BO - 1) / W4_BO, (m + W4_BM - 1) / W4_BM);
    w4a16_gemm_kernel<<<grid, 256, 0, stream>>>(x, pw, y, m, n, k);
    (void)packed_s;
}
