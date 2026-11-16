// FP16 x FP16 -> FP32 GEMM, one fixed shape (M=1024,N=1024,K=262144), tensor cores.
// Round 6: same 128x256 tile / split-K=4 / 3-stage cp.async pipeline as round 5
// (identical shared and DRAM traffic), but 512 threads = 16 warps instead of 8.
// All 8 warps stalled together (0.19 eligible), so doubling warps lets the second
// half issue while the first waits on ldmatrix/MIO. Warp tile 32x64 keeps the
// register budget at 64 accum + 48 fragment regs, under the 128 cap for 512 threads.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 512;             // 16 warps, 4x4, 32x64 warp tile
constexpr int STAGES = 3;
constexpr int SPLIT = 4;                 // -> 4*8*4 = 128 blocks
constexpr int KP = K / SPLIT;            // 65536
constexpr int NUM_K = KP / BK;           // 2048 stages
constexpr int ASTRIDE = BK + 8;          // 40 halves = 80 B   (16B aligned, conflict free)
constexpr int BSTRIDE = BN + 8;          // 264 halves = 528 B (16B aligned, conflict free)
constexpr int A_HALVES = STAGES * BM * ASTRIDE;
constexpr int B_HALVES = STAGES * BK * BSTRIDE;
constexpr int SMEM_BYTES = (A_HALVES + B_HALVES) * 2;   // 81408
constexpr int NTILES = (M / BM) * (N / BN);             // 32
constexpr int TILE_ELEMS = BM * BN;                     // 32768
}  // namespace gk

__device__ float g_ws[gk::SPLIT * gk::NTILES * gk::TILE_ELEMS];  // 16 MB partial workspace
__device__ int   g_cnt[gk::NTILES];                              // zero-initialised counters

__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int NG>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NG) : "memory");
}

__global__ void __launch_bounds__(512, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gk;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);   // [STAGES][BM][ASTRIDE]
    __half* Bs = As + A_HALVES;                         // [STAGES][BK][BSTRIDE]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;   // 0..3 -> 32 rows per warp
    const int wn = warp & 3;    // 0..3 -> 64 cols per warp

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kbase = blockIdx.z * KP;

    // A: 512 chunks (1 per thread); B: 1024 chunks (2 per thread)
    const int a_row = tid >> 2, a_col = (tid & 3) * 8;    // a_row 0..127
    const int b_row = tid >> 5, b_col = (tid & 31) * 8;   // b_row 0..15

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto issue = [&](int s, int k0) {
        const int ab = s * BM * ASTRIDE, bb = s * BK * BSTRIDE;
        cp_async16((unsigned)__cvta_generic_to_shared(&As[ab + a_row * ASTRIDE + a_col]),
                   A + (std::size_t)(bm + a_row) * K + k0 + a_col);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = b_row + r * 16;
            cp_async16((unsigned)__cvta_generic_to_shared(&Bs[bb + row * BSTRIDE + b_col]),
                       B + (std::size_t)(k0 + row) * N + bn + b_col);
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue(s, kbase + s * BK);
        cp_async_commit();
    }

    int stg = 0;
    for (int kk = 0; kk < NUM_K; ++kk) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const int nxt = kk + STAGES - 1;
        int sn = stg + STAGES - 1;
        if (sn >= STAGES) sn -= STAGES;
        if (nxt < NUM_K) issue(sn, kbase + nxt * BK);
        cp_async_commit();

        const __half* Ab = As + stg * BM * ASTRIDE;
        const __half* Bb = Bs + stg * BK * BSTRIDE;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(fa[i], Ab + (wm * 32 + i * 16) * ASTRIDE + ks * 16, ASTRIDE);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::load_matrix_sync(fb[j], Bb + (ks * 16) * BSTRIDE + wn * 64 + j * 16, BSTRIDE);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
        }
        stg = (stg + 1 == STAGES) ? 0 : stg + 1;
    }

    cp_async_wait<0>();
    __syncthreads();

    // ---- epilogue 1: partial tile -> workspace (coalesced float4) ----
    float* buf = reinterpret_cast<float*>(smem_raw) + warp * 256;
    const int tile = blockIdx.y * (N / BN) + blockIdx.x;
    float* wbase = g_ws + (std::size_t)(blockIdx.z * NTILES + tile) * TILE_ELEMS;

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::store_matrix_sync(buf, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r0 = wm * 32 + i * 16;
            const int c0 = wn * 64 + j * 16;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int idx = lane + q * 32;
                const int rr = idx >> 2;
                const int cc = (idx & 3) << 2;
                const float4 v = *reinterpret_cast<const float4*>(&buf[rr * 16 + cc]);
                *reinterpret_cast<float4*>(&wbase[(r0 + rr) * BN + c0 + cc]) = v;
            }
            __syncwarp();
        }

    // ---- epilogue 2: last block of the tile sums the SPLIT K chunks into C ----
    __threadfence();
    __syncthreads();
    __shared__ int isLast;
    if (tid == 0) {
        const int old = atomicAdd(&g_cnt[tile], 1);
        isLast = (old == SPLIT - 1);
        if (isLast) g_cnt[tile] = 0;
    }
    __syncthreads();
    if (!isLast) return;

    float* cbase = C + (std::size_t)bm * N + bn;
    constexpr int V4 = TILE_ELEMS / 4;               // 8192 float4
#pragma unroll 4
    for (int e = tid; e < V4; e += THREADS) {
        const int r = e >> 6;                        // 64 float4 per 256-float row
        const int c = (e & 63) << 2;
        float4 s = *reinterpret_cast<const float4*>(&g_ws[(std::size_t)tile * TILE_ELEMS + r * BN + c]);
#pragma unroll
        for (int z = 1; z < SPLIT; ++z) {
            const float4 a =
                *reinterpret_cast<const float4*>(&g_ws[(std::size_t)(z * NTILES + tile) * TILE_ELEMS + r * BN + c]);
            s.x += a.x; s.y += a.y; s.z += a.z; s.w += a.w;
        }
        *reinterpret_cast<float4*>(&cbase[(std::size_t)r * N + c]) = s;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool inited = false;
    if (!inited) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        inited = true;
    }
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
