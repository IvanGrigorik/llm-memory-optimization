// Tiled float32 transpose. Grid axes swapped (blockIdx.x walks input ROWS) so
// concurrent blocks append sequentially to the same output rows.
// Change vs round 8: tile is 32 rows x 64 cols with 512 threads (4 elements per
// thread). Same 48 warps/SM, but the number of concurrently written output rows
// (concurrent blocks * tile area / rows) drops ~4x, i.e. ~100 long sequential
// write streams instead of ~350, while read chunks stay 256 B.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TR = 32;   // tile rows  (input rows)
constexpr int TC = 64;   // tile cols  (input cols)
}

__global__ __launch_bounds__(512, 3)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    __shared__ float tile[TR][TC + 1];

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x * TR;   // x indexes input rows
    const int col0 = blockIdx.y * TC;   // y indexes input columns

    // ---- load: one float4 per thread, 2 rows x 256 B per warp instruction ----
    {
        const int r  = tid >> 4;          // 0..31
        const int lc = (tid & 15) << 2;   // 0,4,...,60
        const int gr = row0 + r;
        if (gr < rows && col0 + lc < cols) {
            const float4 v = *(const float4*)(input + (size_t)gr * cols + col0 + lc);
            tile[r][lc]     = v.x;
            tile[r][lc + 1] = v.y;
            tile[r][lc + 2] = v.z;
            tile[r][lc + 3] = v.w;
        }
    }
    __syncthreads();

    // ---- store: one float4 per thread, 4 output rows x 128 B per warp instruction ----
    {
        const int c  = tid >> 3;          // 0..63  tile column = input column
        const int rg = (tid & 7) << 2;    // 0,4,...,28  tile row group
        const int gc = col0 + c;          // output row
        const int gr = row0 + rg;         // output col
        if (gc < cols && gr < rows) {
            float4 v;
            v.x = tile[rg][c];
            v.y = tile[rg + 1][c];
            v.z = tile[rg + 2][c];
            v.w = tile[rg + 3][c];
            *(float4*)(output + (size_t)gc * rows + gr) = v;
        }
    }
}

// Generic path for shapes whose rows/cols are not multiples of 4 (alignment).
__global__ void transpose_kernel_generic(const float* __restrict__ input, float* __restrict__ output,
                                         int rows, int cols) {
    __shared__ float tile[32][33];
    const int c = blockIdx.x * 32 + threadIdx.x;  // input column
    const int r = blockIdx.y * 32 + threadIdx.y;  // input row
    if (r < rows && c < cols)
        tile[threadIdx.y][threadIdx.x] = input[(size_t)r * cols + c];
    __syncthreads();
    const int orow = blockIdx.y * 32 + threadIdx.x;  // output column = input row
    const int ocol = blockIdx.x * 32 + threadIdx.y;  // output row    = input column
    if (orow < rows && ocol < cols)
        output[(size_t)ocol * rows + orow] = tile[threadIdx.x][threadIdx.y];
}

inline void launch_transpose(const float* input, float* output, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((rows & 3) == 0 && (cols & 3) == 0) {
        const dim3 block(512);
        const dim3 grid((rows + TR - 1) / TR, (cols + TC - 1) / TC);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
    } else {
        const dim3 block(32, 32);
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel_generic<<<grid, block, 0, stream>>>(input, output, rows, cols);
    }
}
