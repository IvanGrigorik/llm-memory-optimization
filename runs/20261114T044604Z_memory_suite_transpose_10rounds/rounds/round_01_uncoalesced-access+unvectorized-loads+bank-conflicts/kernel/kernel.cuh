// Round 1: tiled transpose.
//  * Uncoalesced access: 64x64 tile staged in shared memory, so both the input row
//    walk and the output column walk touch global memory contiguously.
//  * Unvectorized loads: 128-bit float4 global loads and stores; each thread owns
//    a 4x4 sub-block that is transposed in registers.
//  * Bank conflicts: shared tile kept in transposed float4 layout with an XOR
//    swizzle (index j ^ ((c>>2)&7), row stride 64 floats) instead of padding, so
//    both the STS.128 and LDS.128 phases hit 8 distinct bank groups.
//  * Shapes whose rows/cols are not multiples of 4 use a scalar 32x32 tiled path.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

__global__ __launch_bounds__(256)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    // 16 KB: float4 tile[64][16] for the vector path, float[32][33] alias for the fallback.
    __shared__ __align__(16) float smem[64 * 64];
    const int tx = threadIdx.x;   // 0..15, 4 columns each -> 64
    const int ty = threadIdx.y;   // 0..15, 4 rows each    -> 64

    if (((rows | cols) & 3) == 0) {
        float4* tile = reinterpret_cast<float4*>(smem);      // tile[c*16 + j]
        const int cg = blockIdx.x * 64 + 4 * tx;             // input column base
        const int rg = blockIdx.y * 64 + 4 * ty;             // input row base

        float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a1 = a0, a2 = a0, a3 = a0;
        if (cg < cols) {
            const float* p = input + static_cast<std::size_t>(rg) * cols + cg;
            if (rg + 0 < rows) a0 = *reinterpret_cast<const float4*>(p);
            if (rg + 1 < rows) a1 = *reinterpret_cast<const float4*>(p + cols);
            if (rg + 2 < rows) a2 = *reinterpret_cast<const float4*>(p + 2 * cols);
            if (rg + 3 < rows) a3 = *reinterpret_cast<const float4*>(p + 3 * cols);
        }
        // 4x4 register transpose, then vectorized swizzled shared store.
        const int jl = ty ^ (tx & 7);
        tile[(4 * tx + 0) * 16 + jl] = make_float4(a0.x, a1.x, a2.x, a3.x);
        tile[(4 * tx + 1) * 16 + jl] = make_float4(a0.y, a1.y, a2.y, a3.y);
        tile[(4 * tx + 2) * 16 + jl] = make_float4(a0.z, a1.z, a2.z, a3.z);
        tile[(4 * tx + 3) * 16 + jl] = make_float4(a0.w, a1.w, a2.w, a3.w);
        __syncthreads();

        const int orow = blockIdx.x * 64 + 4 * ty;           // output row base
        const int ocol = blockIdx.y * 64 + 4 * tx;           // output column base
        if (ocol < rows) {
            const int jr = tx ^ (ty & 7);
            float* obase = output + static_cast<std::size_t>(orow) * rows + ocol;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (orow + k < cols) {
                    *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(k) * rows) =
                        tile[(4 * ty + k) * 16 + jr];
                }
            }
        }
    } else {
        // Scalar fallback for odd shapes: coalesced 32x32 tile, stride 33 (conflict free).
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
    }
}

inline void launch_transpose(const float* input, float* output, int rows, int cols,
                             cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const int tile = (((rows | cols) & 3) == 0) ? 64 : 32;
    const dim3 block(16, 16);
    const dim3 grid((cols + tile - 1) / tile, (rows + tile - 1) / tile);
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
