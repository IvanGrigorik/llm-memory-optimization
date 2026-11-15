// Round 7, built on round 1 (the 2.179x champion).
//  * Uncoalesced access: unchanged 64x64 shared tile -> the input row walk and the
//    output column walk are both fully coalesced 128-bit warp runs (2 x 256 B per
//    instruction).
//  * Bank conflicts: unchanged XOR swizzle chunk ^ lane on the transposed tile;
//    every 8-lane STS.128 / LDS.128 phase hits 8 distinct bank groups. No padding,
//    16 KB per block.
//  * Exposed load latency: a block now owns two vertically adjacent 64x64 tiles that
//    share the single 16 KB buffer. Tile 1's four independent 128-bit loads are
//    issued right after tile 0's shared store, so they are in flight while tile 0 is
//    read out of shared and written to global: the block no longer idles for a whole
//    load round trip before it can store anything. Keeping ONE buffer (instead of
//    two) holds shared at 16 KB -> 5 blocks/SM = 40 warps, which the cp.async
//    double-buffer rounds (2,3,5) had to give up. Loads use __ldcs (zero reuse) so
//    the input stream does not evict the write stream from L2.
//    Bonus: the pair writes 128 contiguous output columns per row (512 B) instead of
//    256 B, halving the number of output DRAM rows a block touches.
//  * Shapes where rows or cols are not multiples of 4 keep the scalar 32x32 stride-33
//    fallback.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace tr_detail {
constexpr int TILE = 64;        // 64x64 element tile -> 16 KB shared
constexpr int CH   = TILE / 4;  // 16 float4 chunks per shared row
}

__global__ __launch_bounds__(256, 5)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    using namespace tr_detail;
    __shared__ __align__(16) float smem[TILE * TILE];
    const int tx = threadIdx.x;   // 0..15 -> 4 input columns / 4 output rows
    const int ty = threadIdx.y;   // 0..15 -> 4 input rows    / 4 output columns

    if (((rows | cols) & 3) != 0) {
        // Scalar fallback for odd shapes: 32x32 tile, stride 33 (conflict free).
        float* st = smem;
        const int cbase = blockIdx.x * 32;
        const int rbase = blockIdx.y * 32;
        const int lin = ty * 16 + tx;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = lin + i * 256;
            const int r = idx >> 5, c = idx & 31;
            const int gr = rbase + r, gc = cbase + c;
            st[r * 33 + c] = (gr < rows && gc < cols)
                ? input[static_cast<std::size_t>(gr) * cols + gc] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = lin + i * 256;
            const int c = idx >> 5, r = idx & 31;
            const int gr = rbase + r, gc = cbase + c;
            if (gr < rows && gc < cols)
                output[static_cast<std::size_t>(gc) * rows + gr] = st[r * 33 + c];
        }
        return;
    }

    float4* tile = reinterpret_cast<float4*>(smem);
    const int cg  = blockIdx.x * TILE + 4 * tx;        // input column base
    const int rg0 = blockIdx.y * (2 * TILE) + 4 * ty;  // tile 0 input row base
    const int rg1 = rg0 + TILE;                        // tile 1 input row base
    const int jl  = ty ^ (tx & 7);                     // swizzled chunk, write side

    // ---- tile 0: four independent 128-bit streaming loads ----
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = a0, a2 = a0, a3 = a0;
    if (cg < cols) {
        const float* p = input + static_cast<std::size_t>(rg0) * cols + cg;
        if (rg0 + 0 < rows) a0 = __ldcs(reinterpret_cast<const float4*>(p));
        if (rg0 + 1 < rows) a1 = __ldcs(reinterpret_cast<const float4*>(p + cols));
        if (rg0 + 2 < rows) a2 = __ldcs(reinterpret_cast<const float4*>(p + 2 * cols));
        if (rg0 + 3 < rows) a3 = __ldcs(reinterpret_cast<const float4*>(p + 3 * cols));
    }
    // 4x4 register transpose -> vectorized swizzled shared store.
    tile[(4 * tx + 0) * CH + jl] = make_float4(a0.x, a1.x, a2.x, a3.x);
    tile[(4 * tx + 1) * CH + jl] = make_float4(a0.y, a1.y, a2.y, a3.y);
    tile[(4 * tx + 2) * CH + jl] = make_float4(a0.z, a1.z, a2.z, a3.z);
    tile[(4 * tx + 3) * CH + jl] = make_float4(a0.w, a1.w, a2.w, a3.w);

    // ---- prefetch tile 1: overlaps tile 0's shared read + global store ----
    float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 b1 = b0, b2 = b0, b3 = b0;
    if (cg < cols) {
        const float* p = input + static_cast<std::size_t>(rg1) * cols + cg;
        if (rg1 + 0 < rows) b0 = __ldcs(reinterpret_cast<const float4*>(p));
        if (rg1 + 1 < rows) b1 = __ldcs(reinterpret_cast<const float4*>(p + cols));
        if (rg1 + 2 < rows) b2 = __ldcs(reinterpret_cast<const float4*>(p + 2 * cols));
        if (rg1 + 3 < rows) b3 = __ldcs(reinterpret_cast<const float4*>(p + 3 * cols));
    }
    __syncthreads();

    const int orow  = blockIdx.x * TILE + 4 * ty;       // output rows (= input cols)
    const int ocol0 = blockIdx.y * (2 * TILE) + 4 * tx; // output cols (= input rows)
    const int jr    = tx ^ (ty & 7);                    // swizzled chunk, read side

    if (ocol0 < rows) {
        float* ob = output + static_cast<std::size_t>(orow) * rows + ocol0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (orow + k < cols)
                *reinterpret_cast<float4*>(ob + static_cast<std::size_t>(k) * rows) =
                    tile[(4 * ty + k) * CH + jr];
        }
    }
    __syncthreads();   // all tile-0 reads done before the buffer is overwritten

    tile[(4 * tx + 0) * CH + jl] = make_float4(b0.x, b1.x, b2.x, b3.x);
    tile[(4 * tx + 1) * CH + jl] = make_float4(b0.y, b1.y, b2.y, b3.y);
    tile[(4 * tx + 2) * CH + jl] = make_float4(b0.z, b1.z, b2.z, b3.z);
    tile[(4 * tx + 3) * CH + jl] = make_float4(b0.w, b1.w, b2.w, b3.w);
    __syncthreads();

    const int ocol1 = ocol0 + TILE;
    if (ocol1 < rows) {
        float* ob = output + static_cast<std::size_t>(orow) * rows + ocol1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (orow + k < cols)
                *reinterpret_cast<float4*>(ob + static_cast<std::size_t>(k) * rows) =
                    tile[(4 * ty + k) * CH + jr];
        }
    }
}

inline void launch_transpose(const float* input, float* output, int rows, int cols,
                             cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 block(16, 16);
    if (((rows | cols) & 3) != 0) {
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
        return;
    }
    const dim3 grid((cols + tr_detail::TILE - 1) / tr_detail::TILE,
                    (rows + 2 * tr_detail::TILE - 1) / (2 * tr_detail::TILE));
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
