#pragma once
#include <cuda_runtime.h>
#include <cstddef>

// Round 9, built on round 1 (2.179x, still the fastest measured round; the cp.async /
// persistent-grid variants of rounds 2-5 all lost occupancy and lost time).
//  * Exposed load latency (synchronous loads): occupancy is already at the hardware
//    cap, so the fix is less per-block and less per-thread latency rather than more
//    stages. __launch_bounds__(256,6) pins 6 blocks/SM (16 KB shared each, 48 warps),
//    so the single __syncthreads always has five other blocks to cover it; the tile
//    bounds checks are hoisted into one branch so a full tile issues four back-to-back
//    unpredicated LDG.128; and the store phase reads all four float4 out of shared
//    first (four independent LDS.128) and only then issues the four STG.128, so the
//    stores no longer serialize behind shared-memory latency.
//  * Bank conflicts: unchanged conflict-free XOR chunk swizzle, jl = ty^(tx&7) on the
//    STS.128 side and jr = tx^(ty&7) on the LDS.128 side; each 8-lane 128-bit phase
//    hits 8 distinct 16-B bank groups. No padding, 16 KB per block.
//  * Kept from round 1: 64x64 tile, 256 threads, 4x4 register transpose, 128-bit
//    global accesses both ways, and the scalar 32x32 stride-33 path for shapes whose
//    rows or cols are not multiples of 4.

namespace tr_detail {
constexpr int TILE = 64;        // 64x64 element tile -> 16 KB shared
constexpr int CH   = TILE / 4;  // 16 float4 chunks per shared row
}

__global__ __launch_bounds__(256, 6)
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
    const int cg = blockIdx.x * TILE + 4 * tx;   // input column base
    const int rg = blockIdx.y * TILE + 4 * ty;   // input row base
    const int jl = ty ^ (tx & 7);                // swizzled chunk, write side

    float4 a0, a1, a2, a3;
    if (cg < cols && rg + 3 < rows) {
        // Full tile: four independent 128-bit loads, nothing between them.
        const float* p = input + static_cast<std::size_t>(rg) * cols + cg;
        a0 = *reinterpret_cast<const float4*>(p);
        a1 = *reinterpret_cast<const float4*>(p + cols);
        a2 = *reinterpret_cast<const float4*>(p + 2 * cols);
        a3 = *reinterpret_cast<const float4*>(p + 3 * cols);
    } else {
        a0 = make_float4(0.f, 0.f, 0.f, 0.f);
        a1 = a0; a2 = a0; a3 = a0;
        if (cg < cols) {
            const float* p = input + static_cast<std::size_t>(rg) * cols + cg;
            if (rg + 0 < rows) a0 = *reinterpret_cast<const float4*>(p);
            if (rg + 1 < rows) a1 = *reinterpret_cast<const float4*>(p + cols);
            if (rg + 2 < rows) a2 = *reinterpret_cast<const float4*>(p + 2 * cols);
            if (rg + 3 < rows) a3 = *reinterpret_cast<const float4*>(p + 3 * cols);
        }
    }
    // 4x4 register transpose -> vectorized swizzled shared store.
    tile[(4 * tx + 0) * CH + jl] = make_float4(a0.x, a1.x, a2.x, a3.x);
    tile[(4 * tx + 1) * CH + jl] = make_float4(a0.y, a1.y, a2.y, a3.y);
    tile[(4 * tx + 2) * CH + jl] = make_float4(a0.z, a1.z, a2.z, a3.z);
    tile[(4 * tx + 3) * CH + jl] = make_float4(a0.w, a1.w, a2.w, a3.w);
    __syncthreads();

    const int orow = blockIdx.x * TILE + 4 * ty;   // output rows (= input cols)
    const int ocol = blockIdx.y * TILE + 4 * tx;   // output cols (= input rows)
    if (ocol >= rows) return;
    const int jr = tx ^ (ty & 7);                  // swizzled chunk, read side
    float* ob = output + static_cast<std::size_t>(orow) * rows + ocol;

    if (orow + 3 < cols) {
        // Full tile: four independent shared reads first, then four coalesced stores.
        const float4 v0 = tile[(4 * ty + 0) * CH + jr];
        const float4 v1 = tile[(4 * ty + 1) * CH + jr];
        const float4 v2 = tile[(4 * ty + 2) * CH + jr];
        const float4 v3 = tile[(4 * ty + 3) * CH + jr];
        *reinterpret_cast<float4*>(ob) = v0;
        *reinterpret_cast<float4*>(ob + rows) = v1;
        *reinterpret_cast<float4*>(ob + 2 * rows) = v2;
        *reinterpret_cast<float4*>(ob + 3 * rows) = v3;
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            if (orow + k < cols)
                *reinterpret_cast<float4*>(ob + static_cast<std::size_t>(k) * rows) =
                    tile[(4 * ty + k) * CH + jr];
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
                    (rows + tr_detail::TILE - 1) / tr_detail::TILE);
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
