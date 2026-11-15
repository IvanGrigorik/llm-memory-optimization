// Tiled float32 transpose. 64x64 tile staged in shared memory (stride 65 to
// remove bank conflicts), 128-bit global loads and 128-bit global stores on the
// aligned interior, guarded scalar paths for partial / unaligned tiles.
// Change: streaming cache hints (__ldcs / __stcs) - no reuse, keep L2 free.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE   = 64;            // tile edge
constexpr int BLK    = 16;            // block 16x16 = 256 threads
constexpr int STRIDE = TILE + 1;      // 65 floats: no shared bank conflicts
constexpr int ITER   = TILE / BLK;    // 4
constexpr int NELEM  = BLK * BLK;     // 256 threads
constexpr int TOT    = TILE * TILE;   // 4096 elements per tile
}

__global__ void transpose_kernel(const float* __restrict__ input,
                                 float* __restrict__ output,
                                 int rows, int cols) {
    __shared__ float tile[TILE][STRIDE];

    const int r0 = blockIdx.y * TILE;
    const int c0 = blockIdx.x * TILE;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // ---------------- load: global row-major -> shared transposed -------------
    if ((cols & 3) == 0 && c0 + TILE <= cols) {
        float4 v[ITER];
#pragma unroll
        for (int i = 0; i < ITER; ++i) {
            const int r = r0 + ty + i * BLK;
            v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < rows)
                v[i] = __ldcs(reinterpret_cast<const float4*>(input + (std::size_t)r * cols + (c0 + 4 * tx)));
        }
#pragma unroll
        for (int i = 0; i < ITER; ++i) {
            const int rr = ty + i * BLK;
            const int cb = 4 * tx;
            tile[cb + 0][rr] = v[i].x;
            tile[cb + 1][rr] = v[i].y;
            tile[cb + 2][rr] = v[i].z;
            tile[cb + 3][rr] = v[i].w;
        }
    } else {
#pragma unroll
        for (int k = 0; k < TOT / NELEM; ++k) {
            const int idx = ty * BLK + tx + k * NELEM;
            const int rr  = idx / TILE;
            const int cc  = idx % TILE;
            const int r = r0 + rr, c = c0 + cc;
            tile[cc][rr] = (r < rows && c < cols)
                         ? __ldcs(input + (std::size_t)r * cols + c) : 0.f;
        }
    }
    __syncthreads();

    // ---------------- store: shared transposed -> global row-major ------------
    if ((rows & 3) == 0 && r0 + TILE <= rows) {
#pragma unroll
        for (int i = 0; i < ITER; ++i) {
            const int cc = ty + i * BLK;
            const int c  = c0 + cc;
            if (c < cols) {
                const int rb = 4 * tx;
                float4 v;
                v.x = tile[cc][rb + 0];
                v.y = tile[cc][rb + 1];
                v.z = tile[cc][rb + 2];
                v.w = tile[cc][rb + 3];
                __stcs(reinterpret_cast<float4*>(output + (std::size_t)c * rows + (r0 + rb)), v);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < TOT / NELEM; ++k) {
            const int idx = ty * BLK + tx + k * NELEM;
            const int cc  = idx / TILE;
            const int rr  = idx % TILE;
            const int r = r0 + rr, c = c0 + cc;
            if (r < rows && c < cols) __stcs(output + (std::size_t)c * rows + r, tile[cc][rr]);
        }
    }
}

inline void launch_transpose(const float* input, float* output, int rows, int cols,
                             cudaStream_t stream) {
    const dim3 block(BLK, BLK);
    const dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
