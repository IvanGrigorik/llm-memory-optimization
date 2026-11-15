// Round 4, built on round 1.
//  * Missing reuse: the staged tile is widened to 128 input columns x 64 input rows
//    (32 KB) so each warp reads 512 B contiguous (one memory request instead of two)
//    and the number of DRAM page activations per byte is halved; tiles are walked in
//    4x4 super-tile order so concurrently resident blocks stay inside a 512x256
//    window of input and output, and inputs use the evict-first __ldcs hint (no
//    element is ever read twice, so the L2 is left to the dirty output lines).
//  * Exposed load latency: a persistent grid-stride loop keeps the next tile's 4x4
//    register block in flight while the current tile is transposed out of shared
//    memory, so tile t+1's LDG latency hides behind tile t's LDS+STG phase.
//  * Fix: the super-tile index space is padded (stx*GX by sty*GY), so the loop bound
//    must be that padded tile count, not ntx*nty, or edge tiles are never visited.
//  * Unchanged from round 1: 4x4 register transpose, XOR swizzle (conflict free for
//    the 128-bit store and load phases), 128-bit global accesses on both sides, and
//    the scalar 32x32 stride-33 path for shapes not divisible by 4.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace tr_detail {
constexpr int TW = 128;          // tile width  (input cols) -> 32 groups of 4
constexpr int TH = 64;           // tile height (input rows) -> 16 groups of 4
constexpr int CH = TH / 4;       // 16 float4 chunks per shared row
constexpr int SH = TW * TH;      // 8192 floats = 32 KB
constexpr int GX = 4, GY = 4;    // super-tile grouping: 16 tiles per group
}

__global__ __launch_bounds__(512, 3)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    using namespace tr_detail;
    __shared__ __align__(16) float smem[SH];
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..15

    if (((rows | cols) & 3) != 0) {
        // Scalar fallback for odd shapes: 32x32 tile, stride 33 (conflict free).
        float* st = smem;
        const int cbase = blockIdx.x * 32;
        const int rbase = blockIdx.y * 32;
        const int lin = ty * 32 + tx;               // 0..511
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = lin + i * 512;
            const int r = idx >> 5, c = idx & 31;
            const int gr = rbase + r, gc = cbase + c;
            st[r * 33 + c] = (gr < rows && gc < cols)
                ? input[static_cast<std::size_t>(gr) * cols + gc] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = lin + i * 512;
            const int c = idx >> 5, r = idx & 31;
            const int gr = rbase + r, gc = cbase + c;
            if (gr < rows && gc < cols)
                output[static_cast<std::size_t>(gc) * rows + gr] = st[r * 33 + c];
        }
        return;
    }

    const int ntx = (cols + TW - 1) / TW;
    const int nty = (rows + TH - 1) / TH;
    const int stx = (ntx + GX - 1) / GX;
    const int sty = (nty + GY - 1) / GY;
    const int npt = (stx * GX) * (sty * GY);   // padded tile count = loop bound

    float4* tile = reinterpret_cast<float4*>(smem);

    // Super-tile order: 16 consecutive block indices stay in one 512x256 element box.
    auto coords = [&](int b, int& bx, int& by) {
        const int s = b >> 4, w = b & 15;
        const int sx = s % stx, sy = s / stx;
        bx = (sx << 2) + (w & 3);
        by = (sy << 2) + (w >> 2);
    };
    auto take = [&](int& cur, int& bx, int& by) -> bool {
        while (cur < npt) {
            int x, y;
            coords(cur, x, y);
            cur += gridDim.x;
            if (x < ntx && y < nty) { bx = x; by = y; return true; }
        }
        return false;
    };

    float4 r0, r1, r2, r3;

    // 4 input rows x 4 input columns per thread, one 512 B run per warp and row.
    auto fetch = [&](int bx, int by) {
        const int cg = bx * TW + 4 * tx;
        const int rg = by * TH + 4 * ty;
        r0 = r1 = r2 = r3 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (cg < cols) {
            const float* p = input + static_cast<std::size_t>(rg) * cols + cg;
            if (rg < rows)     r0 = __ldcs(reinterpret_cast<const float4*>(p));
            if (rg + 1 < rows) r1 = __ldcs(reinterpret_cast<const float4*>(p + cols));
            if (rg + 2 < rows) r2 = __ldcs(reinterpret_cast<const float4*>(p + 2 * cols));
            if (rg + 3 < rows) r3 = __ldcs(reinterpret_cast<const float4*>(p + 3 * cols));
        }
    };

    // 4x4 register transpose into the transposed shared tile; chunk ty XOR (tx&7)
    // keeps every 8-thread 128-bit phase on distinct bank groups.
    auto stage = [&]() {
        const int pos = ty ^ (tx & 7);
        tile[(4 * tx + 0) * CH + pos] = make_float4(r0.x, r1.x, r2.x, r3.x);
        tile[(4 * tx + 1) * CH + pos] = make_float4(r0.y, r1.y, r2.y, r3.y);
        tile[(4 * tx + 2) * CH + pos] = make_float4(r0.z, r1.z, r2.z, r3.z);
        tile[(4 * tx + 3) * CH + pos] = make_float4(r0.w, r1.w, r2.w, r3.w);
    };

    // Warp = 2 output rows x 256 B, 16 B per thread, chunk u XOR (v&7) for bank spread.
    auto store = [&](int bx, int by) {
        const int u = tx & 15;                  // output column group (16 x 4 = 64)
        const int v = (tx >> 4) | (ty << 1);    // output row group   (32 x 4 = 128)
        const int ocol = by * TH + 4 * u;
        if (ocol >= rows) return;
        const int orow0 = bx * TW + 4 * v;
        const int pos = u ^ (v & 7);
        float* obase = output + static_cast<std::size_t>(orow0) * rows + ocol;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (orow0 + k < cols)
                *reinterpret_cast<float4*>(obase + static_cast<std::size_t>(k) * rows) =
                    tile[(4 * v + k) * CH + pos];
        }
    };

    // One-wave persistent grid with a one-deep register prefetch across tiles.
    int cursor = blockIdx.x;
    int cbx, cby;
    if (!take(cursor, cbx, cby)) return;
    fetch(cbx, cby);
    int nbx, nby;
    while (take(cursor, nbx, nby)) {
        __syncthreads();        // stage fully read before it is refilled
        stage();
        fetch(nbx, nby);        // in flight during the store phase below
        __syncthreads();
        store(cbx, cby);
        cbx = nbx; cby = nby;
    }
    __syncthreads();
    stage();
    __syncthreads();
    store(cbx, cby);
}

inline void launch_transpose(const float* input, float* output, int rows, int cols,
                             cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 block(32, 16);
    if (((rows | cols) & 3) != 0) {
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
        return;
    }
    const long long ntx = (cols + 127) / 128;
    const long long nty = (rows + 63) / 64;
    const long long npt = ((ntx + 3) / 4) * 4 * (((nty + 3) / 4) * 4);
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
    int grid = static_cast<int>(npt < static_cast<long long>(s_wave)
                                    ? npt : static_cast<long long>(s_wave));
    if (grid < 1) grid = 1;
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
