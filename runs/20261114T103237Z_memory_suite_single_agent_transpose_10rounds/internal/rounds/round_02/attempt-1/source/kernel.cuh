// Tiled float32 transpose. 64x64 tile staged in padded shared memory;
// float4 (16 B) global loads AND stores. Input is read with __ldcs (evict-first)
// so the read stream does not evict the dirty output lines from the 96 MB L2.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE = 64;          // 64x64 elements per block
constexpr int TILE_THREADS = 256; // 16 col-groups x 16 row-groups
}

// Fast path: requires rows % 4 == 0 and cols % 4 == 0 (guarantees float4 alignment).
__global__ __launch_bounds__(256, 6)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];

    const int tid = threadIdx.x;
    const int row0 = blockIdx.y * TILE;
    const int col0 = blockIdx.x * TILE;

    // ---- load: coalesced float4 reads along a row, scalar stores into shared ----
    const int lr = tid >> 4;         // tile row   0..15
    const int lc = (tid & 15) << 2;  // tile col   0,4,...,60
#pragma unroll
    for (int i = 0; i < TILE / 16; ++i) {
        const int r  = lr + (i << 4);
        const int gr = row0 + r;
        if (gr < rows && col0 + lc < cols) {
            const float4 v = __ldcs(reinterpret_cast<const float4*>(
                input + static_cast<std::size_t>(gr) * cols + col0 + lc));
            tile[r][lc]     = v.x;
            tile[r][lc + 1] = v.y;
            tile[r][lc + 2] = v.z;
            tile[r][lc + 3] = v.w;
        }
    }
    __syncthreads();

    // ---- store: read a column of the tile, pack float4 of 4 input rows, one 16 B store ----
    const int sc = tid >> 4;         // tile col (input column) 0..15
    const int sr = (tid & 15) << 2;  // tile row group         0,4,...,60
#pragma unroll
    for (int i = 0; i < TILE / 16; ++i) {
        const int c  = sc + (i << 4);
        const int gc = col0 + c;   // output row  = input column
        const int gr = row0 + sr;  // output col  = input row
        if (gc < cols && gr < rows) {
            float4 v;
            v.x = tile[sr][c];
            v.y = tile[sr + 1][c];
            v.z = tile[sr + 2][c];
            v.w = tile[sr + 3][c];
            *reinterpret_cast<float4*>(output + static_cast<std::size_t>(gc) * rows + gr) = v;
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
        tile[threadIdx.y][threadIdx.x] = input[static_cast<std::size_t>(r) * cols + c];
    __syncthreads();
    const int orow = blockIdx.y * 32 + threadIdx.x;  // output column = input row
    const int ocol = blockIdx.x * 32 + threadIdx.y;  // output row    = input column
    if (orow < rows && ocol < cols)
        output[static_cast<std::size_t>(ocol) * rows + orow] = tile[threadIdx.x][threadIdx.y];
}

inline void launch_transpose(const float* input, float* output, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((rows & 3) == 0 && (cols & 3) == 0) {
        const dim3 block(TILE_THREADS);
        const dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
    } else {
        const dim3 block(32, 32);
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel_generic<<<grid, block, 0, stream>>>(input, output, rows, cols);
    }
}
