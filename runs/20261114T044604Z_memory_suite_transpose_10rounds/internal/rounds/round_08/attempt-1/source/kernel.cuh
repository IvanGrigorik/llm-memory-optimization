#pragma once
#include <cuda_runtime.h>
#include <cstddef>

// Round 8, built on round 1 (2.179x, the best measured; every cp.async /
// persistent-grid variant of rounds 2,3,5 lost occupancy and lost time).
//  * Exposed load latency (synchronous loads): 64x64 tile / 256 threads / 16 KB
//    shared already sits at the 48-warp cap (6 blocks/SM), and a whole 16 KB tile
//    is in flight while a block is in its load phase (~96 KB/SM), far above the
//    ~5 KB/SM needed to cover DRAM latency, so the fix is not more stages but a
//    tighter load phase: the bounds checks are hoisted into one branch so a full
//    tile issues four back-to-back LDG.128 with no predication, and
//    __launch_bounds__(256,6) pins 6 blocks/SM so the single __syncthreads always
//    has other blocks to fill it.
//  * Bank conflicts: unchanged XOR chunk swizzle jl = ty^(tx&7) on the write side
//    and jr = tx^(ty&7) on the read side; each 8-lane 128-bit phase hits 8
//    distinct bank groups, no padding, 16 KB/block.
//  * Both streams are single-use, so loads use __ldcs and stores __stcs
//    (evict-first): the 256 MiB read and 256 MiB write stop competing for L2.
//  * Shapes where rows or cols are not multiples of 4 keep the scalar 32x32
//    stride-33 fallback.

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
    if (cg < cols && rg < rows) {
        // Full tile: four independent 128-bit streaming loads, nothing between them.
        const float* p = input + static_cast<std::size_t>(rg) * cols + cg;
        a0 = __ldcs(reinterpret_cast<const float4*>(p));
        a1 = __ldcs(reinterpret_cast<const float4*>(p + cols));
        a2 = __ldcs(reinterpret_cast<const float4*>(p + 2 * cols));
        a3 = __ldcs(reinterpret_cast<const float4*>(p + 3 * cols));
    } else {
        a0 = make_float4(0.f, 0.f, 0.f, 0.f);
        a1 = a0; a2 = a0; a3 = a0;
        if (cg < cols) {
            const float* p = input + static_cast<std::size_t>(rg) * cols + cg;
            if (rg + 0 < rows) a0 = __ldcs(reinterpret_cast<const float4*>(p));
            if (rg + 1 < rows) a1 = __ldcs(reinterpret_cast<const float4*>(p + cols));
            if (rg + 2 < rows) a2 = __ldcs(reinterpret_cast<const float4*>(p + 2 * cols));
            if (rg + 3 < rows) a3 = __ldcs(reinterpret_cast<const float4*>(p + 3 * cols));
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
    const int jr   = tx ^ (ty & 7);                // swizzled chunk, read side

    if (ocol < rows) {
        float* ob = output + static_cast<std::size_t>(orow) * rows + ocol;
        if (orow < cols) {
            // Full tile: four unpredicated coalesced 128-bit streaming stores.
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                __stcs(reinterpret_cast<float4*>(ob + static_cast<std::size_t>(k) * rows),
                       tile[(4 * ty + k) * CH + jr]);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                if (orow + k < cols)
                    __stcs(reinterpret_cast<float4*>(ob + static_cast<std::size_t>(k) * rows),
                           tile[(4 * ty + k) * CH + jr]);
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
                    (rows + tr_detail::TILE - 1) / tr_detail::TILE);
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
