
// FP16xFP16 -> FP32 GEMM, single shape M=N=1024, K=262144, sm_89.
// Round 12: 256x256 output tile with BK=32 and 3 cp.async stages (96 KB).
// Per k-tile a block loads 32 KB instead of 48 KB for the same amount of mma
// work, so the shared/L2 read volume per FLOP drops by a third, and 3 stages
// give an 8192-cycle prefetch window instead of 4096 (the loads could not
// finish inside one k-tile, which is what the barrier stalls were).
// 512 threads = 16 warps in a 2x8 grid of 128x32 warp tiles; the A fragments
// are interleaved with the mma so only one is live at a time (no spills).
// split-K=8 -> 16 tiles x 8 chunks = 128 blocks; partials in a scratch buffer
// summed by a separate reduce kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 256, BN = 256, BK = 32;
constexpr int THREADS = 512;
constexpr int STAGES = 3;
constexpr int SPLIT = 8;
constexpr int KCHUNK = K / SPLIT;      // 32768
constexpr int NK = KCHUNK / BK;        // 1024
constexpr int A_HALVES = BM * BK;      // 8192 halves = 16 KB
constexpr int B_HALVES = BK * BN;      // 8192 halves = 16 KB
constexpr int A_STAGE = A_HALVES * 2;  // 16384 B
constexpr int B_STAGE = B_HALVES * 2;  // 16384 B
constexpr int STAGE_BYTES = A_STAGE + B_STAGE;   // 32768
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES; // 98304
constexpr int TILE_ELEMS = BM * BN;    // 65536
constexpr int TILES = (M / BM) * (N / BN);       // 16
constexpr int SLOTS = SPLIT;
}  // namespace gk

__device__ float g_part[gk::TILES * gk::SLOTS * gk::TILE_ELEMS];   // 32 MB scratch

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
    __half* As = reinterpret_cast<__half*>(smem_raw);            // [STAGES][256][32]
    __half* Bs = As + STAGES * A_HALVES;                        // [STAGES][32][256]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 3, wn = warp & 7;      // 2 x 8 warp grid, 128x32 each
    const int tile = blockIdx.x / SPLIT, chunk = blockIdx.x % SPLIT;
    const int bm = (tile >> 2) * BM, bn = (tile & 3) * BN;
    const int kbase = chunk * KCHUNK;

    // cp.async addressing: per-thread constant, affine in stage and k-tile
    const int a_row = tid >> 1;                    // 0..255
    const int a_q = tid & 1;                       // 2 of the 4 chunks per row
    const uint32_t a_soff = smem_addr(As) + (uint32_t)((a_row * 4 + (a_q ^ (a_row & 3))) * 16);
    const uint32_t a_soff2 = smem_addr(As) + (uint32_t)((a_row * 4 + ((a_q + 2) ^ (a_row & 3))) * 16);
    const __half* a_gbase = A + (std::size_t)(bm + a_row) * K + kbase + a_q * 8;
    const int b_row = tid >> 4;                    // 0..31
    const int b_q = tid & 15;                      // 16 of the 32 chunks per row
    const uint32_t b_soff = smem_addr(Bs) + (uint32_t)((b_row * 32 + (b_q ^ (b_row & 7))) * 16);
    const uint32_t b_soff2 = smem_addr(Bs) + (uint32_t)((b_row * 32 + ((b_q + 16) ^ (b_row & 7))) * 16);
    const __half* b_gbase = B + (std::size_t)(kbase + b_row) * N + bn + b_q * 8;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const uint32_t soa = (uint32_t)s * A_STAGE;
        const uint32_t sob = (uint32_t)s * B_STAGE;
        cp_async16(a_soff + soa, a_gbase + s * BK);
        cp_async16(a_soff2 + soa, a_gbase + s * BK + 16);
        cp_async16(b_soff + sob, b_gbase + (std::size_t)s * BK * N);
        cp_async16(b_soff2 + sob, b_gbase + (std::size_t)s * BK * N + 16 * 8);
        cp_commit();
    }

    float acc[8][4][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // ldmatrix addressing: lane -> (row, 8-half chunk), XOR swizzle
    const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lchunk = lane >> 4;
    const int m7 = lane & 7;
    uint32_t ab[8], bb;
    ab[0] = smem_addr(As) + (uint32_t)((wm * 128 + lrow) * 64);
#pragma unroll
    for (int i = 1; i < 8; ++i) ab[i] = ab[0] + (uint32_t)(i * 16 * 64);
    bb = smem_addr(Bs) + (uint32_t)(lrow * 512 + (((wn * 4 + lchunk) ^ m7) * 16));
    const uint32_t bb1 = smem_addr(Bs) + (uint32_t)(lrow * 512 + (((wn * 4 + 2 + lchunk) ^ m7) * 16));

    int sw = STAGES - 1, cs = 0;

    for (int it = 0; it < NK; ++it) {
        cp_wait<STAGES - 2>();
        __syncthreads();

        const int pf = it + STAGES - 1;
        if (pf < NK) {
            const uint32_t soa = (uint32_t)sw * A_STAGE;
            const uint32_t sob = (uint32_t)sw * B_STAGE;
            cp_async16(a_soff + soa, a_gbase + pf * BK);
            cp_async16(a_soff2 + soa, a_gbase + pf * BK + 16);
            cp_async16(b_soff + sob, b_gbase + (std::size_t)pf * BK * N);
            cp_async16(b_soff2 + sob, b_gbase + (std::size_t)pf * BK * N + 16 * 8);
            sw = (sw + 1 == STAGES) ? 0 : sw + 1;
        }
        cp_commit();

        const uint32_t so = (uint32_t)cs * A_STAGE;
        cs = (cs + 1 == STAGES) ? 0 : cs + 1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b[4][2];
            const uint32_t bd = so + (uint32_t)(ks * 16 * 512);
            ldm_x4t(b[0][0], b[0][1], b[1][0], b[1][1], bb + bd);
            ldm_x4t(b[2][0], b[2][1], b[3][0], b[3][1], bb1 + bd);
            const int ck = 2 * ks + lchunk;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t a[4];
                const uint32_t r = (uint32_t)(wm * 128 + i * 16 + lrow);
                ldm_x4(a[0], a[1], a[2], a[3], ab[i] + so + (uint32_t)((ck ^ (r & 3)) * 16));
#pragma unroll
                for (int j = 0; j < 4; ++j) mma16816(acc[i][j], a, b[j]);
            }
        }
    }

    // epilogue: partial tile -> this block's scratch slot (no atomics)
    float* S = g_part + (std::size_t)(tile * SLOTS + chunk) * TILE_ELEMS;
    const int cr = lane >> 2, cc = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = wm * 128 + i * 16 + cr;
            const int c0 = wn * 32 + j * 8 + cc;
            *reinterpret_cast<float2*>(S + r0 * BN + c0) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(S + (r0 + 8) * BN + c0) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
}

__global__ void reduce_kernel(float* __restrict__ C) {
    using namespace gk;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // float4 index in C
    if (i >= (M * N) / 4) return;
    const int t = (i >> 16) * 4 + ((i >> 6) & 3);          // tile: 256 rows x 64 float4
    const int idx = ((i >> 8) & 255) * 64 + (i & 63);      // float4 index inside the tile
    const float4* base = reinterpret_cast<const float4*>(g_part + (std::size_t)t * SLOTS * TILE_ELEMS);
    float4 o = base[idx];
#pragma unroll
    for (int p = 1; p < SLOTS; ++p) {
        const float4 y = base[p * (TILE_ELEMS / 4) + idx];
        o.x += y.x; o.y += y.y; o.z += y.z; o.w += y.w;
    }
    reinterpret_cast<float4*>(C)[i] = o;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        init = true;
    }
    gemm_kernel<<<TILES * SPLIT, THREADS, SMEM_BYTES, stream>>>(A, B, C);
    reduce_kernel<<<(M * N / 4 + 255) / 256, 256, 0, stream>>>(C);
}
