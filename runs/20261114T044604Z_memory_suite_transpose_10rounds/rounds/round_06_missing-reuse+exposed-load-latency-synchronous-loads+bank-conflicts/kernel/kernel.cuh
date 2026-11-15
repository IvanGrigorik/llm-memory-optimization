// Round 6, built on round 1 (still the fastest round, 2.179x).
//  * Missing reuse: a transpose has no per-element reuse, so the reuse that pays off is
//    DRAM page locality across blocks. The tile grid is now walked in 8x8 super-tile
//    groups (flat 1-D grid, decoded in the kernel), so the ~850 concurrently resident
//    blocks read 2 KB runs of every input row and write 2 KB runs of every output row
//    instead of scattering 256 B pieces over the whole 256 MB output. That cuts DRAM
//    page activations per byte by ~8x on the write stream, which round 1's x-major
//    order could not make long (its writes touched all 8192 output rows at once).
//  * Exposed load latency: kept 6 blocks/SM = 48 warps (the 1536-thread cap) and the
//    four independent 128-bit LDGs per thread, all issued before the register
//    transpose. cp.async staging measured slower in rounds 2/3/5 (it needs a second
//    shared stage, which halves resident blocks, and it can only stage the input
//    layout, not the transposed one), so latency is hidden by block-level overlap.
//  * Bank conflicts: unchanged XOR swizzle (chunk ^ lane) on the transposed tile; the
//    256 B shared row stride is two bank periods, so every 8-lane STS.128 and LDS.128
//    phase hits 8 distinct bank groups. No padding, 16 KB per block.
//  * Unchanged: 4x4 register transpose, 128-bit global accesses both ways, and the
//    scalar 32x32 stride-33 path for shapes not divisible by 4.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace tr_detail {
constexpr int TILE = 64;         // 64x64 element tile -> 16 KB shared
constexpr int CH   = TILE / 4;   // 16 float4 chunks per shared row
constexpr int GS   = 8;          // 8x8 tiles per super-tile group (64 blocks)
constexpr int GB   = GS * GS;    // blocks per group
}

__global__ __launch_bounds__(256)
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

    // 8x8 super-tile decode: 64 consecutive blocks cover a 512x512 element box, i.e.
    // 2 KB per row on the input side and 2 KB per row on the output side.
    const int ntx = (cols + TILE - 1) / TILE;
    const int nty = (rows + TILE - 1) / TILE;
    const int stx = (ntx + GS - 1) / GS;
    const int s   = blockIdx.x / GB;
    const int w   = blockIdx.x % GB;
    const int bx  = ((s % stx) * GS) + (w & (GS - 1));
    const int by  = ((s / stx) * GS) + (w / GS);
    if (bx >= ntx || by >= nty) return;   // padding of the last group row/column

    float4* tile = reinterpret_cast<float4*>(smem);
    const int cg = bx * TILE + 4 * tx;    // input column base
    const int rg = by * TILE + 4 * ty;    // input row base

    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = a0, a2 = a0, a3 = a0;
    if (cg < cols) {                      // four independent 128-bit loads in flight
        const float* p = input + static_cast<std::size_t>(rg) * cols + cg;
        if (rg + 0 < rows) a0 = *reinterpret_cast<const float4*>(p);
        if (rg + 1 < rows) a1 = *reinterpret_cast<const float4*>(p + cols);
        if (rg + 2 < rows) a2 = *reinterpret_cast<const float4*>(p + 2 * cols);
        if (rg + 3 < rows) a3 = *reinterpret_cast<const float4*>(p + 3 * cols);
    }
    // 4x4 register transpose, then vectorized swizzled shared store.
    const int jl = ty ^ (tx & 7);
    tile[(4 * tx + 0) * CH + jl] = make_float4(a0.x, a1.x, a2.x, a3.x);
    tile[(4 * tx + 1) * CH + jl] = make_float4(a0.y, a1.y, a2.y, a3.y);
    tile[(4 * tx + 2) * CH + jl] = make_float4(a0.z, a1.z, a2.z, a3.z);
    tile[(4 * tx + 3) * CH + jl] = make_float4(a0.w, a1.w, a2.w, a3.w);
    __syncthreads();

    const int orow = bx * TILE + 4 * ty;   // output row base    (= input column)
    const int ocol = by * TILE + 4 * tx;   // output column base (= input row)
    if (ocol < rows) {
        const int jr = tx ^ (ty & 7);
        float* obase = output + static_cast<std::size_t>(orow) * rows + ocol;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (orow + k < cols)
                *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(k) * rows) =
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
    const long long ntx = (cols + 63) / 64;
    const long long nty = (rows + 63) / 64;
    const long long stx = (ntx + 7) / 8;
    const long long sty = (nty + 7) / 8;
    long long nb = stx * sty * 64;          // padded group grid, 1-D launch order
    if (nb > 2147483647LL) nb = 2147483647LL;
    transpose_kernel<<<static_cast<unsigned>(nb), block, 0, stream>>>(input, output,
                                                                     rows, cols);
}
