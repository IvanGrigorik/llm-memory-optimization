// Round 5, built on round 1.
//  * Producer-consumer conflicts + Exposed load latency: global->shared traffic is
//    16 B cp.async.cg with a 4-deep pipeline (8 KB per stage, 32 KB shared). All NS
//    stages are filled by the prologue and awaited with cp.async.wait_group(NS-1), so
//    three tiles stay in flight while the current one is transposed out of shared
//    memory. 512 threads and 32 KB keep 3 blocks/SM = 48 warps, i.e. round 1's
//    occupancy plus a real pipeline (rounds 2/3 had 2 stages and only 24 warps).
//  * Tile is 32 input cols x 64 input rows: a warp store is 2 output rows x 256 B and
//    a warp cp.async is 4 rows x 128 B. A persistent one-wave grid walks tiles in
//    row-major order so resident blocks read long contiguous input runs.
//  * Bank conflicts: staged tile is row-major (cp.async needs 16 B contiguity) with the
//    float4 chunk XORed by (row>>2)&7, so 16 B write phases hit 8 distinct bank groups
//    and the four scalar column reads spread over 8 banks.
//  * Unchanged from round 1: 128-bit global accesses both ways, packed 32 B sectors,
//    and the scalar 32x32 stride-33 fallback for shapes not divisible by 4.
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

constexpr int TW  = 32;       // input cols per tile -> 32 output rows per tile
constexpr int TH  = 64;       // input rows per tile -> 64 floats (256 B) output runs
constexpr int CH  = TW / 4;   // 8 float4 chunks per staged row
constexpr int STG = TW * TH;  // floats per stage (8 KB)
constexpr int NS  = 4;        // pipeline stages

}  // namespace tr_detail

__global__ __launch_bounds__(512, 3)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    using namespace tr_detail;
    __shared__ __align__(16) float smem[NS * STG];   // 4 stages x 8 KB = 32 KB

    const int tx = threadIdx.x;   // 0..15 -> 4 input rows  / 4 output columns
    const int ty = threadIdx.y;   // 0..31 -> output row inside the tile

    if (((rows | cols) & 3) != 0) {
        // Scalar fallback for odd shapes: 32x32 tile, stride 33 (conflict free).
        float* st = smem;
        const int cbase = blockIdx.x * 32;
        const int rbase = blockIdx.y * 32;
        const int lin = ty * 16 + tx;                 // 0..511
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = lin + i * 512;
            const int r = id >> 5, c = id & 31;
            const int gr = rbase + r, gc = cbase + c;
            st[r * 33 + c] = (gr < rows && gc < cols)
                ? input[static_cast<std::size_t>(gr) * cols + gc] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = lin + i * 512;
            const int c = id >> 5, r = id & 31;
            const int gr = rbase + r, gc = cbase + c;
            if (gr < rows && gc < cols)
                output[static_cast<std::size_t>(gc) * rows + gr] = st[r * 33 + c];
        }
        return;
    }

    const int ntx = (cols + TW - 1) / TW;
    const int nty = (rows + TH - 1) / TH;

    // Persistent one-wave grid: step the flat tile cursor by gridDim.x. Splitting the
    // step into (q, rr) once keeps the per-tile coordinate update division free.
    const int G  = gridDim.x;
    const int q  = G / ntx;
    const int rr = G - q * ntx;

    int sx = blockIdx.x % ntx;      // tile currently stored
    int sy = blockIdx.x / ntx;
    if (sy >= nty) return;
    int lx = sx, ly = sy;           // tile currently loaded (NS tiles ahead)

    float4* tile = reinterpret_cast<float4*>(smem);
    const int rl   = 2 * ty + (tx >> 3);                      // staged row (0..63)
    const int dch  = (tx & 7) ^ ((rl >> 2) & 7);              // swizzled float4 chunk
    const int lcol = 4 * (tx & 7);                            // input column offset
    const int sbase = 4 * ((ty >> 2) ^ (tx & 7)) + (ty & 3);  // column read offset
    const int ocol = 4 * tx;                                  // output column offset

    auto advance = [&](int& x, int& y) {
        x += rr;
        if (x >= ntx) { x -= ntx; y += q + 1; } else { y += q; }
    };

    // One 16 B cp.async per thread per tile, committed as its own pipeline group.
    auto load = [&](int bx, int by, int s) {
        const int r = by * TH + rl;
        const int c = bx * TW + lcol;
        if (r < rows && c < cols)
            cp_async16(tile + s * (TH * CH) + rl * CH + dch,
                       input + static_cast<std::size_t>(r) * cols + c);
        cp_commit();
    };

    // Four scalar column reads, one 128-bit store: warp = 2 output rows x 256 B.
    auto store = [&](int bx, int by, int s) {
        const int orow = bx * TW + ty;        // output row    (= input column)
        const int ocl  = by * TH + ocol;      // output column (= input row)
        if (orow >= cols || ocl >= rows) return;
        const float* base = smem + s * STG + sbase;
        float4 b;
        b.x = base[(4 * tx + 0) * TW];
        b.y = base[(4 * tx + 1) * TW];
        b.z = base[(4 * tx + 2) * TW];
        b.w = base[(4 * tx + 3) * TW];
        *reinterpret_cast<float4*>(output + static_cast<std::size_t>(orow) * rows + ocl) = b;
    };

    // Fill every stage before the first store.
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        if (ly < nty) { load(lx, ly, s); advance(lx, ly); }
        else cp_commit();
    }

    int stage = 0;
    while (sy < nty) {
        cp_wait<NS - 1>();      // oldest in-flight tile has landed
        __syncthreads();
        store(sx, sy, stage);
        __syncthreads();        // stage fully read before it is refilled
        if (ly < nty) { load(lx, ly, stage); advance(lx, ly); }
        else cp_commit();
        stage = (stage + 1) & (NS - 1);
        advance(sx, sy);
    }
    cp_wait<0>();
}

inline void launch_transpose(const float* input, float* output, int rows, int cols,
                             cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 block(16, 32);
    if (((rows | cols) & 3) != 0) {
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
        return;
    }
    const long long ntx = (cols + 31) / 32;
    const long long nt = ntx * ((rows + 63) / 64);
    static int s_wave = 0;                  // resident blocks of one full wave
    if (s_wave == 0) {
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, transpose_kernel, 512, 0);
        if (sms < 1) sms = 1;
        if (per < 1) per = 1;
        s_wave = sms * per;
    }
    int grid = static_cast<int>(nt < static_cast<long long>(s_wave)
                                    ? nt : static_cast<long long>(s_wave));
    if (grid < 1) grid = 1;
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
