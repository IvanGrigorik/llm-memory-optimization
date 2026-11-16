// FP16 x FP16 -> FP32 GEMM, one fixed shape (M=1024,N=1024,K=262144), tensor cores.
// Round 3: keep 128x128 tiles / 2-way split-K / cp.async pipeline, but switch to the
// CUTLASS-style 128-thread (4 warp) 64x64 warp tile: only 8 ldmatrix.x4 per warp per
// 16-k step for 16 MMAs (2.0 MMA/load instead of 1.33), which cuts shared-memory
// wavefronts by a third and halves the warps per barrier. STAGES raised to 4 to keep
// the cp.async pipeline deep with fewer warps.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 128;             // 4 warps, 2x2, 64x64 warp tile
constexpr int STAGES = 4;
constexpr int SPLIT = 2;                 // -> 8*8*2 = 128 blocks
constexpr int KP = K / SPLIT;            // 131072
constexpr int NUM_K = KP / BK;           // 4096 stages
constexpr int ASTRIDE = BK + 8;          // 40 halves = 80 B  (16B aligned, conflict free)
constexpr int BSTRIDE = BN + 8;          // 136 halves = 272 B (16B aligned, conflict free)
constexpr int A_HALVES = STAGES * BM * ASTRIDE;
constexpr int B_HALVES = STAGES * BK * BSTRIDE;
constexpr int SMEM_BYTES = (A_HALVES + B_HALVES) * 2;   // 75776
constexpr int NTILES = (M / BM) * (N / BN);             // 64
constexpr int TILE_ELEMS = BM * BN;                     // 16384
}  // namespace gk

__device__ float g_ws[gk::SPLIT * gk::NTILES * gk::TILE_ELEMS];  // 8 MB partial workspace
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

__global__ void __launch_bounds__(128, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gk;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);   // [STAGES][BM][ASTRIDE]
    __half* Bs = As + A_HALVES;                         // [STAGES][BK][BSTRIDE]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..1 -> 64 rows per warp
    const int wn = warp & 1;    // 0..1 -> 64 cols per warp

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kbase = blockIdx.z * KP;

    // 1024 x 16B chunks per stage, 128 threads -> 8 each (4 for A rows, 4 for B rows)
    const int a_row = tid >> 2, a_col = (tid & 3) * 8;    // a_row 0..31
    const int b_row = tid >> 4, b_col = (tid & 15) * 8;   // b_row 0..7

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto issue = [&](int s, int k0) {
        const int ab = s * BM * ASTRIDE, bb = s * BK * BSTRIDE;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = a_row + r * 32;
            cp_async16((unsigned)__cvta_generic_to_shared(&As[ab + row * ASTRIDE + a_col]),
                       A + (std::size_t)(bm + row) * K + k0 + a_col);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = b_row + r * 8;
            cp_async16((unsigned)__cvta_generic_to_shared(&Bs[bb + row * BSTRIDE + b_col]),
                       B + (std::size_t)(k0 + row) * N + bn + b_col);
        }
    };

    // ---- prologue ----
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
            for (int i = 0; i < 4; ++i)
                wmma::load_matrix_sync(fa[i], Ab + (wm * 64 + i * 16) * ASTRIDE + ks * 16, ASTRIDE);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                wmma::load_matrix_sync(fb[j], Bb + (ks * 16) * BSTRIDE + wn * 64 + j * 16, BSTRIDE);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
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
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::store_matrix_sync(buf, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r0 = wm * 64 + i * 16;
            const int c0 = wn * 64 + j * 16;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int idx = lane + q * 32;          // float4 index 0..63
                const int rr = idx >> 2;
                const int cc = (idx & 3) << 2;
                const float4 v = *reinterpret_cast<const float4*>(&buf[rr * 16 + cc]);
                *reinterpret_cast<float4*>(&wbase[(r0 + rr) * BN + c0 + cc]) = v;
            }
            __syncwarp();
        }

    // ---- epilogue 2: last block of the tile sums the two K halves into C ----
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

    const float* w0 = g_ws + (std::size_t)(0 * NTILES + tile) * TILE_ELEMS;
    const float* w1 = g_ws + (std::size_t)(1 * NTILES + tile) * TILE_ELEMS;
    float* cbase = C + (std::size_t)bm * N + bn;
    constexpr int V4 = TILE_ELEMS / 4;               // 4096 float4
#pragma unroll 4
    for (int e = tid; e < V4; e += THREADS) {
        const int r = e >> 5;
        const int c = (e & 31) << 2;
        const float4 a = *reinterpret_cast<const float4*>(&w0[r * BN + c]);
        const float4 b = *reinterpret_cast<const float4*>(&w1[r * BN + c]);
        float4 s;
        s.x = a.x + b.x; s.y = a.y + b.y; s.z = a.z + b.z; s.w = a.w + b.w;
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
