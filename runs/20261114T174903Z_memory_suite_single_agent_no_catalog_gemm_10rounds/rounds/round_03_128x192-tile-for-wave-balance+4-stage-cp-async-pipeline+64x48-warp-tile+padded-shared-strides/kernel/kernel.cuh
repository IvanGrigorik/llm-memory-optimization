// Pipelined FP16xFP16->FP32 tensor-core GEMM. Only this file changes.
// Fast path: 128x192x32 block tile (704 blocks -> 4.96 waves on 142 SMs),
// 4-stage cp.async pipeline, padded smem strides (bank-conflict-free ldmatrix),
// 8 warps of 64x48 warp tiles (7 ldmatrix per 12 mma), per-warp 16x16
// fragment scratch epilogue with float4 stores.
// Generic path (K or N not a multiple of 8): scalar-load WMMA fallback tile.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gk {
constexpr int BM = 128, BN = 192, BK = 32, STAGES = 4, THREADS = 256;
constexpr int AS_LD = BK + 8;                              // 40 halves
constexpr int BS_LD = BN + 8;                              // 200 halves
constexpr int AS_HALVES = BM * AS_LD;                      // 5120
constexpr int BS_HALVES = BK * BS_LD;                      // 6400
constexpr int STAGE_BYTES = (AS_HALVES + BS_HALVES) * 2;   // 23040
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;           // 92160
constexpr int WM = 64, WN = 48;                            // warp tile, 2x4 warps
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void load_tiles(char* smem, int stage, int k0,
                                           const __half* __restrict__ A, const __half* __restrict__ B,
                                           int M, int N, int K, int bm, int bn, int tid) {
    using namespace gk;
    __half* As = reinterpret_cast<__half*>(smem + stage * STAGE_BYTES);
    __half* Bs = As + AS_HALVES;
    {
        constexpr int ACHUNKS = BM * (BK / 8);                 // 512
        #pragma unroll
        for (int it = 0; it < ACHUNKS / THREADS; ++it) {
            const int idx = tid + it * THREADS;
            const int row = idx / (BK / 8), ch = idx % (BK / 8);
            const int gr = bm + row, gc = k0 + ch * 8;
            cp_async16(As + row * AS_LD + ch * 8, A + (std::size_t)gr * K + gc, (gr < M) && (gc < K));
        }
    }
    {
        constexpr int BCHUNKS = BK * (BN / 8);                 // 768
        #pragma unroll
        for (int it = 0; it < BCHUNKS / THREADS; ++it) {
            const int idx = tid + it * THREADS;
            const int row = idx / (BN / 8), ch = idx % (BN / 8);
            const int gr = k0 + row, gc = bn + ch * 8;
            cp_async16(Bs + row * BS_LD + ch * 8, B + (std::size_t)gr * N + gc, (gr < K) && (gc < N));
        }
    }
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
            float* __restrict__ C, int M, int N, int K) {
    using namespace nvcuda;
    using namespace gk;
    extern __shared__ __align__(16) char smem[];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[3];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][3];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 3; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    const int num_k = (K + BK - 1) / BK;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) load_tiles(smem, s, s * BK, A, B, M, N, K, bm, bn, tid);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (int kt = 0; kt < num_k; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
        __syncthreads();
        const int pf = kt + STAGES - 1;
        if (pf < num_k) load_tiles(smem, pf % STAGES, pf * BK, A, B, M, N, K, bm, bn, tid);
        asm volatile("cp.async.commit_group;\n" ::);

        const int st = kt % STAGES;
        const __half* As = reinterpret_cast<const __half*>(smem + st * STAGE_BYTES);
        const __half* Bs = As + AS_HALVES;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                wmma::load_matrix_sync(af[i], As + (wm * WM + i * 16) * AS_LD + kk, AS_LD);
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                wmma::load_matrix_sync(bf[j], Bs + kk * BS_LD + wn * WN + j * 16, BS_LD);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 3; ++j)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
    }

    // epilogue: one 16x16 float scratch per warp, float4 global stores
    __syncthreads();
    float* scratch = reinterpret_cast<float*>(smem) + warp * 256;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            wmma::store_matrix_sync(scratch, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r0 = bm + wm * WM + i * 16, c0 = bn + wn * WN + j * 16;
            #pragma unroll
            for (int e = lane; e < 64; e += 32) {
                const int rr = e >> 2, cc = (e & 3) * 4;
                const int gr = r0 + rr, gc = c0 + cc;
                if (gr < M && gc < N)
                    *reinterpret_cast<float4*>(C + (std::size_t)gr * N + gc) =
                        *reinterpret_cast<const float4*>(scratch + rr * 16 + cc);
            }
            __syncwarp();
        }
}

// Generic fallback for shapes where 16B-aligned global vectors do not exist.
namespace gg {
constexpr int BM = 64, BN = 64, BK = 16, THREADS = 128;
}

__global__ void __launch_bounds__(128) gemm_kernel_generic(const __half* __restrict__ A,
                                                           const __half* __restrict__ B,
                                                           float* __restrict__ C,
                                                           int M, int N, int K) {
    using namespace nvcuda;
    using namespace gg;
    __shared__ __align__(32) __half As[BM][BK];
    __shared__ __align__(32) __half Bs[BK][BN];
    __shared__ __align__(32) float Cs[THREADS / 32][16][16];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 2, wn = warp % 2;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    const __half zero = __float2half(0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int e = tid; e < BM * BK; e += THREADS) {
            const int r = e / BK, c = e % BK, gr = bm + r, gc = k0 + c;
            As[r][c] = (gr < M && gc < K) ? A[static_cast<std::size_t>(gr) * K + gc] : zero;
        }
        for (int e = tid; e < BK * BN; e += THREADS) {
            const int r = e / BN, c = e % BN, gr = k0 + r, gc = bn + c;
            Bs[r][c] = (gr < K && gc < N) ? B[static_cast<std::size_t>(gr) * N + gc] : zero;
        }
        __syncthreads();
        for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[wm * 32 + i * 16][0], BK);
        for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[0][wn * 32 + j * 16], BN);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        __syncthreads();
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(&Cs[warp][0][0], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int r = bm + wm * 32 + i * 16 + e / 16, c = bn + wn * 32 + j * 16 + e % 16;
                if (r < M && c < N) C[static_cast<std::size_t>(r) * N + c] = Cs[warp][e / 16][e % 16];
            }
            __syncwarp();
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    using namespace gk;
    if (M <= 0 || N <= 0) return;
    if (K > 0 && (K % 8 == 0) && (N % 8 == 0)) {
        static bool smem_ready = false;
        if (!smem_ready) {
            cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            smem_ready = true;
        }
        const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
    } else {
        const dim3 grid((N + gg::BN - 1) / gg::BN, (M + gg::BM - 1) / gg::BM);
        gemm_kernel_generic<<<grid, gg::THREADS, 0, stream>>>(A, B, C, M, N, K);
    }
}
