// Tiled float32 transpose with a 4-tile software pipeline.
// Per block: a strip of STRIP column tiles. Loads of tile t+1 go into registers
// before tile t is drained from shared, so global-load latency overlaps the
// shared-read + global-store phase and the barrier bubble shrinks.
// Shared staging is transposed 16-B chunks with an XOR swizzle (conflict-free,
// 128-bit, 16384 B -> 5 blocks/SM). One buffer suffices because the next tile
// waits in registers.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE = 64;
constexpr int TILE_THREADS = 256;
constexpr int CHUNKS = TILE * (TILE / 4);   // 64 columns x 16 chunks of 16 B
constexpr int STRIP = 4;                    // tiles per block
}

__device__ __forceinline__ void load_quad(const float* __restrict__ in, int r, int c,
                                          int rows, int cols,
                                          float4& v0, float4& v1, float4& v2, float4& v3) {
    if (r < rows && c < cols) {
        const size_t base = (size_t)r * cols + c;
        v0 = *(const float4*)(in + base);
        v1 = *(const float4*)(in + base + cols);
        v2 = *(const float4*)(in + base + 2 * cols);
        v3 = *(const float4*)(in + base + 3 * cols);
    }
}

__global__ __launch_bounds__(256, 5)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    __shared__ float4 st[CHUNKS];

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.y * TILE;
    const int bx0  = blockIdx.x * STRIP;

    const int br = tid >> 4;          // sub-block row 0..15
    const int bc = tid & 15;          // sub-block col 0..15
    const int r0 = row0 + (br << 2);  // first input row of this thread
    int c0 = (bx0 * TILE) + (bc << 2);

    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0, v2 = v0, v3 = v0;
    load_quad(input, r0, c0, rows, cols, v0, v1, v2, v3);   // prologue: tile 0

    const int swz = br ^ (bc & 7);
    const int cl  = bc << 2;

    // drain-thread mapping (fixed): 2 output rows per warp, 16 chunks of 4 rows each
    const int lane = tid & 31;
    const int wrp  = tid >> 5;
    const int cl0  = (wrp << 1) + (lane >> 4);
    const int h    = lane & 15;
    const int gr   = row0 + (h << 2);
    const bool drain_ok = (gr < rows);

#pragma unroll 1
    for (int t = 0; t < STRIP; ++t) {
        // ---- fill shared (transposed, swizzled 128-bit) ----
        if (r0 < rows && c0 < cols) {
            st[(cl + 0) * 16 + swz] = make_float4(v0.x, v1.x, v2.x, v3.x);
            st[(cl + 1) * 16 + swz] = make_float4(v0.y, v1.y, v2.y, v3.y);
            st[(cl + 2) * 16 + swz] = make_float4(v0.z, v1.z, v2.z, v3.z);
            st[(cl + 3) * 16 + swz] = make_float4(v0.w, v1.w, v2.w, v3.w);
        }
        __syncthreads();

        // ---- prefetch the next tile while the current one is drained ----
        const int c0n = c0 + TILE;
        if (t + 1 < STRIP) load_quad(input, r0, c0n, rows, cols, v0, v1, v2, v3);

        // ---- drain shared -> coalesced float4 global stores ----
        if (drain_ok) {
            const int col0 = (bx0 + t) * TILE;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = cl0 + (i << 4);
                if (col0 + c < cols) {
                    const float4 v = st[c * 16 + (h ^ ((c >> 2) & 7))];
                    *(float4*)(output + (size_t)(col0 + c) * rows + gr) = v;
                }
            }
        }
        __syncthreads();
        c0 = c0n;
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
        const dim3 grid((cols + TILE * STRIP - 1) / (TILE * STRIP), (rows + TILE - 1) / TILE);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
    } else {
        const dim3 block(32, 32);
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel_generic<<<grid, block, 0, stream>>>(input, output, rows, cols);
    }
}
