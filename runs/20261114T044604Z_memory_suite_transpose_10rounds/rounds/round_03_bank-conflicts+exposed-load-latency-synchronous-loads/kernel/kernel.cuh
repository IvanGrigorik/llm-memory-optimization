// Round 3, built on round 1: same tiled transpose, now with an asynchronous two-stage
// global->shared pipeline while keeping round 1's fully coalesced 128-bit store path.
//  * Exposed load latency: the 64x64 tile is staged with 16 B cp.async.cg copies and
//    awaited with cp.async.wait_group(1) over two 16 KB shared stages, so tile t+1
//    streams in while tile t is transposed and stored. Blocks stay resident (one wave)
//    and grid-stride over ~38 tiles each, so the pipeline cost is amortized.
//  * Bank conflicts: staging tile is XOR-swizzled per 16 B chunk, position
//    chunk ^ ((row>>2)&7), so the cp.async stores stay conflict free and the column
//    reads (one float per input row) spread across the bank groups.
//  * Stores keep round 1's 4x4 register transpose: 4 STG.128 per thread, a warp covers
//    2 output rows x 256 B, i.e. fully packed 32 B sectors on both sides.
//  * Shapes whose rows/cols are not multiples of 4 use the scalar 32x32 stride-33 path.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace tr_detail {

__device__ __forceinline__ void cp_async16(void* sptr, const void* gptr) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(sptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gptr));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

}  // namespace tr_detail

__global__ __launch_bounds__(256, 3)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    using namespace tr_detail;
    constexpr int TILE = 64;
    constexpr int CH = TILE / 4;                             // 16 float4 chunks per row
    __shared__ __align__(16) float smem[2 * TILE * TILE];    // 2 stages x 16 KB

    const int tx = threadIdx.x;   // 0..15 -> 4 input rows (become output columns)
    const int ty = threadIdx.y;   // 0..15 -> 4 input cols (become output rows)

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

    const int ntx = (cols + TILE - 1) / TILE;
    const int nt  = ntx * ((rows + TILE - 1) / TILE);
    int idx = blockIdx.x;
    if (idx >= nt) return;

    float4* tile = reinterpret_cast<float4*>(smem);

    // Async 16 B copy of the 4 rows this thread owns (chunk index XORed by row group).
    auto load_tile = [&](int i, int stage) {
        const int cb = (i % ntx) * TILE;
        const int rb = (i / ntx) * TILE;
        float4* base = tile + stage * (TILE * CH);
        const int gc = cb + 4 * tx;
        if (gc < cols) {
            const bool full = (rb + TILE <= rows) && (cb + TILE <= cols);
            const int sw = ty & 7;                 // (local row >> 2) for rows 4*ty..4*ty+3
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int rl = 4 * ty + k;
                const int r = rb + rl;
                if (full || r < rows)
                    cp_async16(base + rl * CH + (tx ^ sw),
                               input + static_cast<std::size_t>(r) * cols + gc);
            }
        }
        cp_commit();
    };

    // Read the 4 input columns of this thread (one float per input row), transpose in
    // registers, write 4 STG.128 -> warp covers 2 output rows x 256 B.
    auto store_tile = [&](int i, int stage) {
        const int cb = (i % ntx) * TILE;
        const int rb = (i / ntx) * TILE;
        const float* base = reinterpret_cast<const float*>(tile + stage * (TILE * CH));
        const int ocol = rb + 4 * tx;              // output columns (= input rows)
        if (ocol >= rows) return;
        const int orow0 = cb + 4 * ty;             // output rows (= input columns)
        const bool full = (rb + TILE <= rows) && (cb + TILE <= cols);
        const int cst = (ty ^ (tx & 7)) << 2;      // swizzled chunk of this thread's column
        float4 b[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int off = cst + m;
            b[m] = make_float4(base[(4 * tx + 0) * TILE + off],
                               base[(4 * tx + 1) * TILE + off],
                               base[(4 * tx + 2) * TILE + off],
                               base[(4 * tx + 3) * TILE + off]);
        }
        float* obase = output + static_cast<std::size_t>(orow0) * rows + ocol;
        if (full) {
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(m) * rows) = b[m];
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                if (orow0 + m < cols)
                    *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(m) * rows) = b[m];
        }
    };

    // Two-stage software pipeline over this block's grid-strided tile list.
    int cur = 0;
    int nxt = idx + gridDim.x;
    load_tile(idx, 0);
    while (nxt < nt) {
        load_tile(nxt, cur ^ 1);   // prefetch next tile while the current one is stored
        cp_wait<1>();
        __syncthreads();
        store_tile(idx, cur);
        __syncthreads();           // stage fully read before it is refilled
        cur ^= 1;
        idx = nxt;
        nxt += gridDim.x;
    }
    cp_wait<0>();
    __syncthreads();
    store_tile(idx, cur);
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
    const long long nt = ntx * ((rows + 63) / 64);
    static int s_wave = 0;                 // resident blocks of one full wave
    if (s_wave == 0) {
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, transpose_kernel, 256, 0);
        if (sms < 1) sms = 1;
        if (per < 1) per = 1;
        s_wave = sms * per;
    }
    int grid = static_cast<int>(nt < static_cast<long long>(s_wave) ? nt
                                                                   : static_cast<long long>(s_wave));
    if (grid < 1) grid = 1;
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
