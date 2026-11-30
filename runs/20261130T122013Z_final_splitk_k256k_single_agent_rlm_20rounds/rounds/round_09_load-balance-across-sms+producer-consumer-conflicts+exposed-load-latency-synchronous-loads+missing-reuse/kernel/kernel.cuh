
// FP16xFP16 -> FP32 GEMM, single shape M=N=1024, K=262144, sm_89.
// Round 9: round-4 kernel (256x128 tile, 16 warps of 32x64, 2-stage cp.async,
// XOR-swizzled shared) but the grid is exactly 142 blocks (one per SM) instead
// of 128, so the 14 otherwise-idle SMs are used (round 4 spent 11% of elapsed
// cycles with SMs idle). The (tile, k-tile) space is a flat list split evenly
// over the 142 blocks; each block covers at most two segments and writes each
// segment's partial tile into its own scratch slot (no atomics), and a small
// tile-parallel reduce kernel sums the ~5 slots per output tile.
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
constexpr int NBLK = 142;              // one block per SM
constexpr int TILE_ELEMS = BM * BN;    // 32768
constexpr int TILES = 32;
constexpr int KTPT = K / BK;           // 4096 k-tiles per output tile
constexpr int U = TILES * KTPT;        // 131072 flat work units
constexpr int NSLOT = 2 * NBLK;        // two segments per block
}  // namespace gk

__device__ float g_part[gk::NSLOT * gk::TILE_ELEMS];   // 37 MB scratch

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

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_HALVES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;          // 8 x 2 warp grid, 32x64 each

    const int sbeg = (int)((long long)blockIdx.x * U / NBLK);
    const int send = (int)((long long)(blockIdx.x + 1) * U / NBLK);

    // cp.async addressing: per-thread constant, affine in stage and k-tile
    const int a_row = tid >> 3;                        // 0..63, +64/+128/+192
    const int a_q = tid & 7;
    const uint32_t a_soff = smem_addr(As) + (uint32_t)((a_row * 8 + (a_q ^ (a_row & 7))) * 16);
    const int b_row = tid >> 4;                        // 0..31, +32
    const int b_q = tid & 15;
    const uint32_t b_soff = smem_addr(Bs) + (uint32_t)((b_row * 16 + (b_q ^ (b_row & 7))) * 16);

    // ldmatrix addressing: lane -> (row, 8-half chunk) with XOR swizzle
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

    const int cr = lane >> 2, cc = 2 * (lane & 3);
    int u = sbeg, seg = 0;

    while (u < send) {
        const int tile = u >> 12;
        const int kt0 = u & 4095;
        int kend = 4096;
        if (send < ((tile + 1) << 12)) kend = send - (tile << 12);
        const int bm = (tile >> 3) * BM, bn = (tile & 7) * BN;

        const __half* ag = A + (std::size_t)(bm + a_row) * K + a_q * 8;
        const __half* bg = B + (std::size_t)b_row * N + bn + b_q * 8;

        float acc[2][8][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

        __syncthreads();                   // previous segment fully consumed
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(a_soff + (uint32_t)i * 8192u, ag + kt0 * BK + i * 64 * K);
#pragma unroll
        for (int i = 0; i < 2; ++i) cp_async16(b_soff + (uint32_t)i * 8192u, bg + (std::size_t)kt0 * BK * N + i * 32 * N);
        cp_commit();

        for (int kt = kt0; kt < kend; ++kt) {
            const int rel = kt - kt0;      // stage parity is segment-relative
            cp_wait<0>();
            __syncthreads();

            const int pf = kt + 1;
            if (pf < kend) {
                const uint32_t soa = (uint32_t)((rel + 1) & 1) * 32768u;
                const uint32_t sob = (uint32_t)((rel + 1) & 1) * 16384u;
#pragma unroll
                for (int i = 0; i < 4; ++i) cp_async16(a_soff + soa + (uint32_t)i * 8192u, ag + pf * BK + i * 64 * K);
#pragma unroll
                for (int i = 0; i < 2; ++i) cp_async16(b_soff + sob + (uint32_t)i * 8192u, bg + (std::size_t)pf * BK * N + i * 32 * N);
            }
            cp_commit();

            const uint32_t soa = (uint32_t)(rel & 1) * 32768u;
            const uint32_t sob = (uint32_t)(rel & 1) * 16384u;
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

        // this segment's partial tile -> its own scratch slot (no atomics)
        float* S = g_part + (std::size_t)(2 * blockIdx.x + seg) * TILE_ELEMS;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r0 = wm * 32 + i * 16 + cr;
                const int c0 = wn * 64 + j * 8 + cc;
                *reinterpret_cast<float2*>(S + r0 * BN + c0) = make_float2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<float2*>(S + (r0 + 8) * BN + c0) = make_float2(acc[i][j][2], acc[i][j][3]);
            }

        u = (tile << 12) + kend;
        ++seg;
    }
}

// one block per (tile, slice); sums the slots of the blocks that covered the tile
__global__ void reduce_kernel(float* __restrict__ C) {
    using namespace gk;
    const int tile = blockIdx.x >> 3;                 // 8 blocks per tile
    const int slice = blockIdx.x & 7;                 // 4 float4 per thread
    const int t = tile;
    int b0 = (int)(((long long)(t << 12) * NBLK) / U);
    int b1 = (int)(((long long)(((t + 1) << 12) - 1) * NBLK) / U);

    const int bm = (t >> 3) * BM, bn = (t & 7) * BN;
    const int base0 = slice * 4096 + threadIdx.x * 4;     // float index inside the tile
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int base = base0 + q * 1024;
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int b = b0; b <= b1; ++b) {
            const int sbeg = (int)((long long)b * U / NBLK);
            const int tb = sbeg >> 12;
            const int slot = 2 * b + ((t == tb) ? 0 : 1);
            const float4* p = reinterpret_cast<const float4*>(g_part + (std::size_t)slot * TILE_ELEMS);
            const float4 y = p[base >> 2];
            o.x += y.x; o.y += y.y; o.z += y.z; o.w += y.w;
        }
        const int r = base / BN, c = base % BN;
        *reinterpret_cast<float4*>(C + (std::size_t)(bm + r) * N + bn + c) = o;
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
    reduce_kernel<<<TILES * 8, 256, 0, stream>>>(C);
}
