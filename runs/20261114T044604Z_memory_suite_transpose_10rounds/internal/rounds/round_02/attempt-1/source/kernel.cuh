// Round 2, built on round 1: 64x64 tiled transpose with a double-buffered cp.async
// pipeline and an XOR-swizzled (padding-free) shared tile.
//  * Exposed load latency: global->shared moves are 16 B cp.async.cg copies, committed
//    per tile and awaited with cp.async.wait_group(1), so tile t+1 streams in while
//    tile t is transposed out of shared memory. Blocks stay resident (one launch wave)
//    and grid-stride over ~38 tiles each, so the pipeline cost is amortized.
//  * Bank conflicts: 16 float4 chunks per tile row with the chunk index XORed by
//    (row & 7); both the cp.async stores and the column LDS.128 reads hit 8 distinct
//    bank groups in every 8-thread phase, with no padding (16 KB per stage, 32 KB).
//  * Kept from round 1: 128-bit global accesses, 4x4 register transpose, scalar 32x32
//    padded-tile fallback for shapes that are not multiples of 4.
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
    constexpr int CH = TILE / 4;              // 16 float4 chunks per tile row
    __shared__ __align__(16) float smem[2 * TILE * TILE];   // 2 stages x 16 KB

    const int tx = threadIdx.x;               // 0..15, 4 columns each -> 64
    const int ty = threadIdx.y;               // 0..15, 4 rows each    -> 64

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

    float4* tile = reinterpret_cast<float4*>(smem);
    const int ntx = (cols + TILE - 1) / TILE;
    const int nty = (rows + TILE - 1) / TILE;
    const int nt  = ntx * nty;

    int idx = blockIdx.x;
    if (idx >= nt) return;

    // Async copy of one 64x64 tile into a shared stage (16 B per thread per row).
    auto load_tile = [&](int i, int stage) {
        const int cb = (i % ntx) * TILE;
        const int rb = (i / ntx) * TILE;
        float4* base = tile + stage * (TILE * CH);
        const bool full = (rb + TILE <= rows) && (cb + TILE <= cols);
        const int c = cb + 4 * tx;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int rl = 4 * ty + k;
            const int r = rb + rl;
            if (full || (r < rows && c < cols))
                cp_async16(base + rl * CH + (tx ^ (rl & 7)),
                           input + static_cast<std::size_t>(r) * cols + c);
        }
        cp_commit();
    };

    // Read the tile transposed (4 column chunks), transpose in registers, store 128-bit.
    auto store_tile = [&](int i, int stage) {
        const int cb = (i % ntx) * TILE;
        const int rb = (i / ntx) * TILE;
        const float4* base = tile + stage * (TILE * CH);
        float4 a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int rl = 4 * ty + k;
            a[k] = base[rl * CH + (tx ^ (rl & 7))];
        }
        float4 b[4];
        b[0] = make_float4(a[0].x, a[1].x, a[2].x, a[3].x);
        b[1] = make_float4(a[0].y, a[1].y, a[2].y, a[3].y);
        b[2] = make_float4(a[0].z, a[1].z, a[2].z, a[3].z);
        b[3] = make_float4(a[0].w, a[1].w, a[2].w, a[3].w);
        const int ocol = rb + 4 * ty;          // output column base (= input row)
        const int orow = cb + 4 * tx;          // output row base    (= input col)
        if (ocol >= rows) return;
        float* obase = output + static_cast<std::size_t>(orow) * rows + ocol;
        if ((cb + TILE <= cols) && (rb + TILE <= rows)) {
            *reinterpret_cast<float4*>(obase) = b[0];
            *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(rows)) = b[1];
            *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(2) * rows) = b[2];
            *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(3) * rows) = b[3];
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m)
                if (orow + m < cols)
                    *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(m) * rows) = b[m];
        }
    };

    // Two-stage software pipeline over the block's tile list.
    int cur = 0;
    int nxt = idx + gridDim.x;
    load_tile(idx, 0);
    while (nxt < nt) {
        load_tile(nxt, cur ^ 1);   // prefetch next tile while current one computes
        cp_wait<1>();
        __syncthreads();
        store_tile(idx, cur);
        __syncthreads();           // everyone done reading before the stage is reused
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
