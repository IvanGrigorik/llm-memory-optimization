// FP16 x FP16 -> FP32 GEMM, one fixed shape (M=1024,N=1024,K=262144), tensor cores.
// Round 5: rounds 1-4 all landed at ~10.2 GB of L1<->L2 traffic in 3.6-3.8 ms
// (~2.8 TB/s) whatever the compute config, so the lever is L2 traffic, not warps.
// Doubling the tile to 128x256 cuts global reads from 8.6 GB to 6.4 GB (-25%).
// 8 warps x 64x64 warp tile keeps the good 2.0 MMA-per-ldmatrix ratio; split-K=4
// restores 128 blocks; STAGES=3 gives a 2-stage prefetch distance.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;             // 8 warps, 2x4, 64x64 warp tile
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

__global__ void __launch_bounds__(256, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gk;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);   // [STAGES][BM][ASTRIDE]
    __half* Bs = As + A_HALVES;                         // [STAGES][BK][BSTRIDE]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;   // 0..1 -> 64 rows per warp
    const int wn = warp & 3;    // 0..3 -> 64 cols per warp

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kbase = blockIdx.z * KP;

    // A: 512 chunks (2 per thread); B: 1024 chunks (4 per thread)
    const int a_row = tid >> 2, a_col = (tid & 3) * 8;    // a_row 0..63
    const int b_row = tid >> 5, b_col = (tid & 31) * 8;   // b_row 0..7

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
        for (int r = 0; r < 2; ++r) {
            const int row = a_row + r * 64;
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
            for (int j = 0; j < 4; ++j) {
                wmma::load_matrix_sync(fb[j], Bb + (ks * 16) * BSTRIDE + wn * 64 + j * 16, BSTRIDE);
#pragma unroll
                for (int i = 0; i < 4; ++i)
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
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::store_matrix_sync(buf, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r0 = wm * 64 + i * 16;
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
