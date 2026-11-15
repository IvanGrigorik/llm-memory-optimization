// Tiled float32 transpose, 64x64 tile in shared memory.
// Each thread owns a 4x4 sub-tile: 4 float4 global loads (coalesced, 16 lanes
// cover 256B of one input row), a 4x4 transpose in registers, then 4 float4
// shared stores. The store phase is the mirror image: 4 float4 shared loads and
// 4 float4 global stores covering 256B of one output row.
// The shared tile has no padding; instead the 4-row groups are rotated by c/4
// (swz) so that both the transposed store and the transposed load are free of
// bank conflicts (4 wavefronts per 128-bit access = the hardware minimum).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE  = 64;             // tile edge
constexpr int BLK   = 16;             // block 16x16 = 256 threads
constexpr int NSH   = TILE * TILE;    // 4096 floats = 16 KiB
constexpr int NELEM = BLK * BLK;      // 256 threads
constexpr int TOT   = TILE * TILE;    // 4096 elements per tile

// shared index for (column c, row r); 4 consecutive rows of one column stay
// contiguous and 16B aligned.
__device__ __forceinline__ int swz(int c, int r) {
    return c * TILE + ((((r >> 2) + (c >> 2)) & 15) << 2) + (r & 3);
}
}

__global__ void transpose_kernel(const float* __restrict__ input,
                                 float* __restrict__ output,
                                 int rows, int cols) {
    __shared__ __align__(16) float sh[NSH];

    const int r0 = blockIdx.y * TILE;
    const int c0 = blockIdx.x * TILE;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // ---------------- load: global row-major -> shared transposed -------------
    if ((cols & 3) == 0 && c0 + TILE <= cols) {
        float m[4][4];
        const int cb = c0 + 4 * tx;
        const int rb = r0 + 4 * ty;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int r = rb + a;
            float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < rows)
                t = *reinterpret_cast<const float4*>(input + (std::size_t)r * cols + cb);
            m[a][0] = t.x; m[a][1] = t.y; m[a][2] = t.z; m[a][3] = t.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 w = make_float4(m[0][j], m[1][j], m[2][j], m[3][j]);
            *reinterpret_cast<float4*>(&sh[swz(4 * tx + j, 4 * ty)]) = w;
        }
    } else {
#pragma unroll
        for (int k = 0; k < TOT / NELEM; ++k) {
            const int idx = ty * BLK + tx + k * NELEM;
            const int rr  = idx / TILE;
            const int cc  = idx % TILE;
            const int r = r0 + rr, c = c0 + cc;
            sh[swz(cc, rr)] = (r < rows && c < cols)
                            ? input[(std::size_t)r * cols + c] : 0.f;
        }
    }
    __syncthreads();

    // ---------------- store: shared transposed -> global row-major ------------
    if ((rows & 3) == 0 && r0 + TILE <= rows) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + 4 * ty + j;
            if (c < cols) {
                const float4 w = *reinterpret_cast<const float4*>(&sh[swz(4 * ty + j, 4 * tx)]);
                *reinterpret_cast<float4*>(output + (std::size_t)c * rows + (r0 + 4 * tx)) = w;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < TOT / NELEM; ++k) {
            const int idx = ty * BLK + tx + k * NELEM;
            const int cc  = idx / TILE;
            const int rr  = idx % TILE;
            const int r = r0 + rr, c = c0 + cc;
            if (r < rows && c < cols) output[(std::size_t)c * rows + r] = sh[swz(cc, rr)];
        }
    }
}

inline void launch_transpose(const float* input, float* output, int rows, int cols,
                             cudaStream_t stream) {
    const dim3 block(BLK, BLK);
    const dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
