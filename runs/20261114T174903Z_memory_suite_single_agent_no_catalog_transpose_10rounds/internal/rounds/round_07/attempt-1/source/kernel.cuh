// Tiled float32 transpose: 64x64 tile, 16x16 block, 4x4 register blocking,
// conflict-free swizzled shared layout, write-through stores (round 6).
// Changes here: loads use __ldcg (L1 hit rate is 0%, the L1 only adds tag work),
// and a fully interior fast path drops all per-row/per-column bounds checks so
// the four 128-bit loads issue back to back with no predication.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE = 64;
constexpr int BLK = 16;
constexpr int NSH = TILE * TILE;
constexpr int NELEM = BLK * BLK;
constexpr int TOT = TILE * TILE;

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

    // whole tile inside the matrix and 4-aligned on both sides?
    const bool inner = ((cols & 3) == 0) & ((rows & 3) == 0) &
                       (c0 + TILE <= cols) & (r0 + TILE <= rows);

    if (inner) {
        const float4* p = reinterpret_cast<const float4*>(input + (std::size_t)(r0 + 4 * ty) * cols + (c0 + 4 * tx));
        const long step = (long)cols >> 2;          // float4 stride of one row
        float m[4][4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const float4 t = __ldcg(p + (long)a * step);
            m[a][0] = t.x; m[a][1] = t.y; m[a][2] = t.z; m[a][3] = t.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 w = make_float4(m[0][j], m[1][j], m[2][j], m[3][j]);
            *reinterpret_cast<float4*>(&sh[swz(4 * tx + j, 4 * ty)]) = w;
        }
    } else if ((cols & 3) == 0 && c0 + TILE <= cols) {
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
            const int rr = idx / TILE;
            const int cc = idx % TILE;
            const int r = r0 + rr, c = c0 + cc;
            sh[swz(cc, rr)] = (r < rows && c < cols)
                            ? input[(std::size_t)r * cols + c] : 0.f;
        }
    }
    __syncthreads();

    if (inner) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + 4 * ty + j;
            const float4 w = *reinterpret_cast<const float4*>(&sh[swz(4 * ty + j, 4 * tx)]);
            __stwt(reinterpret_cast<float4*>(output + (std::size_t)c * rows + (r0 + 4 * tx)), w);
        }
    } else if ((rows & 3) == 0 && r0 + TILE <= rows) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + 4 * ty + j;
            if (c < cols) {
                const float4 w = *reinterpret_cast<const float4*>(&sh[swz(4 * ty + j, 4 * tx)]);
                __stwt(reinterpret_cast<float4*>(output + (std::size_t)c * rows + (r0 + 4 * tx)), w);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < TOT / NELEM; ++k) {
            const int idx = ty * BLK + tx + k * NELEM;
            const int cc = idx / TILE;
            const int rr = idx % TILE;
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
