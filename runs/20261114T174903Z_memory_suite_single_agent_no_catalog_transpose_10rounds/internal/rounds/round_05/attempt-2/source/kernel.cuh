// Tiled float32 transpose, 64x64 tile, 16x16 block, 4x4 register blocking.
// Round 3 kernel + grouped block ordering: the 1D block index is remapped so
// that each group of 64 consecutive blocks covers one 8x8-tile (512x512 element)
// super-tile. A wave of concurrent blocks therefore touches a compact square
// region on both the input and the output side, which keeps DRAM page runs long
// on the store stream instead of spreading them over thousands of output rows.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE  = 64;             // tile edge
constexpr int BLK   = 16;             // block 16x16 = 256 threads
constexpr int NSH   = TILE * TILE;    // 4096 floats = 16 KiB
constexpr int NELEM = BLK * BLK;      // 256 threads
constexpr int TOT   = TILE * TILE;    // 4096 elements per tile
constexpr int GRP   = 8;              // 8x8 tiles per super-tile
constexpr int GBLK  = GRP * GRP;      // 64 blocks per super-tile

// shared index for (column c, row r); 4 consecutive rows of one column stay
// contiguous and 16B aligned, and the 4-row groups are rotated by c/4.
__device__ __forceinline__ int swz(int c, int r) {
    return c * TILE + ((((r >> 2) + (c >> 2)) & 15) << 2) + (r & 3);
}
}

__global__ void transpose_kernel(const float* __restrict__ input,
                                 float* __restrict__ output,
                                 int rows, int cols,
                                 int nsup_x) {
    __shared__ __align__(16) float sh[NSH];

    // grouped mapping: consecutive blocks walk one super-tile, then move on
    const int bid    = blockIdx.x;
    const int within = bid & (GBLK - 1);
    const int super  = bid >> 6;               // GBLK == 64
    const int tx0    = (super % nsup_x) * GRP + (within & (GRP - 1));
    const int ty0    = (super / nsup_x) * GRP + (within >> 3);

    const int r0 = ty0 * TILE;
    const int c0 = tx0 * TILE;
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
    const int gx = (cols + TILE - 1) / TILE;
    const int gy = (rows + TILE - 1) / TILE;
    const int nsup_x = (gx + GRP - 1) / GRP;
    const int nsup_y = (gy + GRP - 1) / GRP;
    transpose_kernel<<<dim3(nsup_x * nsup_y * GBLK), dim3(BLK, BLK), 0, stream>>>(
        input, output, rows, cols, nsup_x);
}
