
// FP16xFP16 -> FP32 GEMM, single shape M=N=1024, K=262144, sm_89.
// Round 15: same inner loop and L2 access pattern as the 2.68 ms kernel, but all
// 142 SMs are used. Blocks 0..127 are the usual (tile, chunk) pairs with 924
// k-tiles each; blocks 128..141 (helpers) take the k-tail [3696,4096) of every
// output tile (32 tails of 400 k-tiles = 914 k-tiles per helper), so every
// block does ~920 k-tiles instead of 1024. Unlike a flat work list, the
// concurrent blocks stay k-aligned, so A/B tiles keep their 8-way / 4-way L2
// reuse. Partials go to 5 scratch slots per tile, summed by a reduce kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 256, BN = 128, BK = 64;
constexpr int THREADS = 512;
constexpr int STAGES = 2;
constexpr int A_HALVES = BM * BK;      // 32 KB
constexpr int B_HALVES = BK * BN;      // 16 KB
constexpr int STAGE_BYTES = (A_HALVES + B_HALVES) * 2;   // 49152
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;         // 98304
constexpr int TILES = 32;
constexpr int TILE_ELEMS = BM * BN;    // 32768
constexpr int NMAIN = 128;             // 32 tiles x 4 chunks
constexpr int NHELP = 14;
constexpr int NBLK = NMAIN + NHELP;    // 142
constexpr int KTPT = K / BK;           // 4096 k-tiles per tile
constexpr int MAINLEN = 946;           // k-tiles per main chunk
constexpr int TAIL0 = 4 * MAINLEN;     // 3784
constexpr int TAILLEN = KTPT - TAIL0;  // 312 (whole tail of a tile, never split)
constexpr int SLOTS = 5;               // 4 main chunks + 1 tail per tile
}  // namespace gk

__device__ float g_part[gk::TILES * gk::SLOTS * gk::TILE_ELEMS];   // 20 MB scratch
__device__ int g_count[gk::TILES];        // per-tile arrival counter (self-resetting)

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NN>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NN)); }

__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldm_x4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Computes one (tile, kt0..kend) segment. NKFIX > 0 means the trip count is a
// compile-time constant (used by the main blocks).
template <int NKFIX>
__device__ __forceinline__ void run_segment(const __half* __restrict__ A, const __half* __restrict__ B,
                                            int tile, int kt0, int kend, int tid, int lane, int wm, int wn,
                                            uint32_t a_soff, uint32_t b_soff,
                                            const uint32_t* cx, const uint32_t* ab, const uint32_t* bb,
                                            float* __restrict__ S, float* __restrict__ C) {
    using namespace gk;
    const int bm = (tile >> 3) * BM, bn = (tile & 7) * BN;
    const int a_row = tid >> 3, a_q = tid & 7;
    const int b_row = tid >> 4, b_q = tid & 15;
    const __half* ag = A + (std::size_t)(bm + a_row) * K + a_q * 8;
    const __half* bg = B + (std::size_t)b_row * N + bn + b_q * 8;

    const int cr = lane >> 2, cc = 2 * (lane & 3);

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    __syncthreads();                        // previous segment fully consumed
#pragma unroll
    for (int i = 0; i < 4; ++i) cp_async16(a_soff + (uint32_t)i * 8192u, ag + kt0 * BK + i * 64 * K);
#pragma unroll
    for (int i = 0; i < 2; ++i) cp_async16(b_soff + (uint32_t)i * 8192u, bg + (std::size_t)kt0 * BK * N + i * 32 * N);
    cp_commit();

    const int nit = (NKFIX > 0) ? NKFIX : (kend - kt0);
    for (int it = 0; it < nit; ++it) {
        const int kt = kt0 + it;
        cp_wait<0>();
        __syncthreads();

        const int pf = kt + 1;
        if (NKFIX > 0 || pf < kend) {
            const uint32_t soa = (uint32_t)((it + 1) & 1) * 32768u;
            const uint32_t sob = (uint32_t)((it + 1) & 1) * 16384u;
#pragma unroll
            for (int i = 0; i < 4; ++i) cp_async16(a_soff + soa + (uint32_t)i * 8192u, ag + pf * BK + i * 64 * K);
#pragma unroll
            for (int i = 0; i < 2; ++i) cp_async16(b_soff + sob + (uint32_t)i * 8192u, bg + (std::size_t)pf * BK * N + i * 32 * N);
        }
        cp_commit();

        const uint32_t soa = (uint32_t)(it & 1) * 32768u;
        const uint32_t sob = (uint32_t)(it & 1) * 16384u;
        uint32_t ab_s[2], bb_s[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) ab_s[i] = ab[i] + soa;
#pragma unroll
        for (int p = 0; p < 4; ++p) bb_s[p] = bb[p] + sob;

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[2][4], b[8][2];
            ldm_x4(a[0][0], a[0][1], a[0][2], a[0][3], ab_s[0] + cx[ks]);
            ldm_x4(a[1][0], a[1][1], a[1][2], a[1][3], ab_s[1] + cx[ks]);
            const uint32_t kso = (uint32_t)(ks * 4096);
            ldm_x4t(b[0][0], b[0][1], b[1][0], b[1][1], bb_s[0] + kso);
            ldm_x4t(b[2][0], b[2][1], b[3][0], b[3][1], bb_s[1] + kso);
            ldm_x4t(b[4][0], b[4][1], b[5][0], b[5][1], bb_s[2] + kso);
            ldm_x4t(b[6][0], b[6][1], b[7][0], b[7][1], bb_s[3] + kso);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) mma16816(acc[i][j], a[i], b[j]);
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r0 = wm * 32 + i * 16 + cr;
            const int c0 = wn * 64 + j * 8 + cc;
            *reinterpret_cast<float2*>(S + r0 * BN + c0) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(S + (r0 + 8) * BN + c0) = make_float2(acc[i][j][2], acc[i][j][3]);
        }

    // last arriving block of this tile sums the slots into C (no separate kernel)
    __shared__ int is_last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int old = atomicAdd(&g_count[tile], 1);
        is_last = (old == SLOTS - 1) ? 1 : 0;
        if (is_last) g_count[tile] = 0;          // reset for the next launch
    }
    __syncthreads();
    if (is_last) {
        const float4* p0 = reinterpret_cast<const float4*>(g_part + (std::size_t)tile * SLOTS * TILE_ELEMS);
        const int bm2 = (tile >> 3) * BM, bn2 = (tile & 7) * BN;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int idx = tid + q * THREADS;                  // float4 index in the tile
            float4 o = p0[idx];
#pragma unroll
            for (int p = 1; p < SLOTS; ++p) {
                const float4 y = p0[p * (TILE_ELEMS / 4) + idx];
                o.x += y.x; o.y += y.y; o.z += y.z; o.w += y.w;
            }
            const int r = idx >> 5, c = (idx & 31) * 4;          // BN/4 = 32 float4 per row
            *reinterpret_cast<float4*>(C + (std::size_t)(bm2 + r) * N + bn2 + c) = o;
        }
    }
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_HALVES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;          // 8 x 2 warp grid, 32x64 each

    const int a_row = tid >> 3, a_q = tid & 7;
    const uint32_t a_soff = smem_addr(As) + (uint32_t)((a_row * 8 + (a_q ^ (a_row & 7))) * 16);
    const int b_row = tid >> 4, b_q = tid & 15;
    const uint32_t b_soff = smem_addr(Bs) + (uint32_t)((b_row * 16 + (b_q ^ (b_row & 7))) * 16);

    const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lchunk = lane >> 4;
    const int m7 = lane & 7;
    uint32_t cx[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) cx[ks] = (uint32_t)(((2 * ks + lchunk) ^ m7) * 16);
    uint32_t ab[2], bb[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) ab[i] = smem_addr(As) + (uint32_t)((wm * 32 + i * 16 + lrow) * 128);
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bb[p] = smem_addr(Bs) + (uint32_t)(lrow * 256 + (((wn * 8 + 2 * p + lchunk) ^ m7) * 16));

    const int bx = blockIdx.x;
    if (bx < NMAIN) {
        const int tile = bx >> 2, chunk = bx & 3;
        float* S = g_part + (std::size_t)(tile * SLOTS + chunk) * TILE_ELEMS;
        run_segment<MAINLEN>(A, B, tile, chunk * MAINLEN, (chunk + 1) * MAINLEN, tid, lane, wm, wn,
                             a_soff, b_soff, cx, ab, bb, S, C);
    } else {
        // whole tile tails, 2 or 3 tiles per helper (no tile is split -> no slot race)
        const int h = bx - NMAIN;
        const int t0 = (int)((long long)h * TILES / NHELP);
        const int t1 = (int)((long long)(h + 1) * TILES / NHELP);
        for (int tile = t0; tile < t1; ++tile) {
            float* S = g_part + (std::size_t)(tile * SLOTS + 4) * TILE_ELEMS;
            run_segment<0>(A, B, tile, TAIL0, KTPT, tid, lane, wm, wn,
                           a_soff, b_soff, cx, ab, bb, S, C);
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        init = true;
    }
    gemm_kernel<<<NBLK, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
