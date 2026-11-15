// Tiled float32 transpose. Staging identical to the fastest round (64x64 tile,
// float4 loads, 4x4 register transpose, XOR-swizzled conflict-free 128-bit
// shared chunks, 256 threads, 5 blocks/SM).
// Change: grid axes swapped so blockIdx.x walks input ROWS. Concurrent blocks
// then share one column tile and all append to the same 64 output rows, making
// the write side a few long sequential DRAM streams instead of ~45k scattered
// 256 B chunks (the read side becomes the scattered one).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE = 64;
constexpr int TILE_THREADS = 256;
constexpr int CHUNKS = TILE * (TILE / 4);   // 64 columns x 16 chunks of 16 B
}

__global__ __launch_bounds__(256, 5)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    __shared__ float4 st[CHUNKS];

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x * TILE;   // swapped: x indexes input rows
    const int col0 = blockIdx.y * TILE;   // swapped: y indexes input columns

    // ---- fill: 4 coalesced float4 loads (4 rows), 4x4 transpose in registers,
    //      4 conflict-free 128-bit shared stores (one per column) ----
    const int br = tid >> 4;          // sub-block row 0..15
    const int bc = tid & 15;          // sub-block col 0..15
    const int r0 = row0 + (br << 2);
    const int c0 = col0 + (bc << 2);
    if (r0 < rows && c0 < cols) {
        const size_t base = (size_t)r0 * cols + c0;
        const float4 v0 = *(const float4*)(input + base);
        const float4 v1 = *(const float4*)(input + base + cols);
        const float4 v2 = *(const float4*)(input + base + 2 * cols);
        const float4 v3 = *(const float4*)(input + base + 3 * cols);
        const int swz = br ^ (bc & 7);
        const int cl  = bc << 2;
        st[(cl + 0) * 16 + swz] = make_float4(v0.x, v1.x, v2.x, v3.x);
        st[(cl + 1) * 16 + swz] = make_float4(v0.y, v1.y, v2.y, v3.y);
        st[(cl + 2) * 16 + swz] = make_float4(v0.z, v1.z, v2.z, v3.z);
        st[(cl + 3) * 16 + swz] = make_float4(v0.w, v1.w, v2.w, v3.w);
    }
    __syncthreads();

    // ---- drain: conflict-free 128-bit shared loads, coalesced float4 global stores ----
    const int lane = tid & 31;
    const int wrp  = tid >> 5;
    const int cl0  = (wrp << 1) + (lane >> 4);  // 0..15
    const int h    = lane & 15;                 // chunk = input rows 4h..4h+3
    const int gr   = row0 + (h << 2);
    if (gr < rows) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = cl0 + (i << 4);
            if (col0 + c < cols) {
                const float4 v = st[c * 16 + (h ^ ((c >> 2) & 7))];
                *(float4*)(output + (size_t)(col0 + c) * rows + gr) = v;
            }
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
        const dim3 block(TILE_THREADS);
        const dim3 grid((rows + TILE - 1) / TILE, (cols + TILE - 1) / TILE);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
    } else {
        const dim3 block(32, 32);
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel_generic<<<grid, block, 0, stream>>>(input, output, rows, cols);
    }
}
