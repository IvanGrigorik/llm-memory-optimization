// FP16 x FP16 -> FP32 GEMM on WMMA tensor cores. Only this file is editable.
// Round 1 rewrite: 128x128x32 tile, 8 warps (2x4 -> 64x32 per warp), 4-stage
// cp.async pipeline (global loads overlap MMA, no exposed load latency),
// 16-byte vectorized global->shared copies with zero-filled tails, padded
// shared leading dimensions (48 / 144 halves) so every fragment row stays
// 32 B aligned and bank conflicts stay low, and float4 epilogue stores when
// C is 16 B aligned. Ragged K/N fall back to a synchronous scalar-fill path.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>

namespace gemm_tile {
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int WARPS_M = 2, WARPS_N = 4;
constexpr int THREADS = WARPS_M * WARPS_N * 32;  // 256
constexpr int WM = BM / WARPS_M;                 // 64 rows per warp
constexpr int WN = BN / WARPS_N;                 // 32 cols per warp
constexpr int NI = WM / 16;                      // 4 a-fragments
constexpr int NJ = WN / 16;                      // 2 b-fragments
constexpr int STAGES = 4;
constexpr int LDA = BK + 16;                     // 48 halves = 96 B
constexpr int LDB = BN + 16;                     // 144 halves = 288 B
constexpr int ASZ = BM * LDA;                    // halves per A stage
constexpr int BSZ = BK * LDB;                    // halves per B stage
constexpr int SMEM_BYTES = STAGES * (ASZ + BSZ) * static_cast<int>(sizeof(__half));

using FragA = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major>;
using FragB = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major>;
using FragC = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;

// Stage one K-slice of the A and B tiles into shared memory with 16-byte
// cp.async copies. Chunks that fall outside A/B are zero-filled, not read.
__device__ __forceinline__ void async_load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                                __half* As, __half* Bs, int bm, int bn, int k0,
                                                int M, int N, int K, int tid) {
    constexpr int ACHUNKS = BM * (BK / 8);
    constexpr int BCHUNKS = BK * (BN / 8);
    #pragma unroll
    for (int e = tid; e < ACHUNKS; e += THREADS) {
        const int r = e / (BK / 8), c = (e % (BK / 8)) * 8;
        const int gr = bm + r, gc = k0 + c;
        const bool ok = (gr < M) && (gc < K);
        __pipeline_memcpy_async(As + r * LDA + c,
                                ok ? (A + static_cast<std::size_t>(gr) * K + gc) : A,
                                16, ok ? 0 : 16);
    }
    #pragma unroll
    for (int e = tid; e < BCHUNKS; e += THREADS) {
        const int r = e / (BN / 8), c = (e % (BN / 8)) * 8;
        const int gr = k0 + r, gc = bn + c;
        const bool ok = (gr < K) && (gc < N);
        __pipeline_memcpy_async(Bs + r * LDB + c,
                                ok ? (B + static_cast<std::size_t>(gr) * N + gc) : B,
                                16, ok ? 0 : 16);
    }
}

// One BK-wide K step of WMMA work for this warp: NI x NJ 16x16x16 multiplies.
__device__ __forceinline__ void mma_tile(const __half* As, const __half* Bs, int wm, int wn,
                                        FragA (&a)[NI], FragB (&b)[NJ], FragC (&acc)[NI][NJ]) {
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
        #pragma unroll
        for (int i = 0; i < NI; ++i)
            nvcuda::wmma::load_matrix_sync(a[i], As + (wm * WM + i * 16) * LDA + kk, LDA);
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
            nvcuda::wmma::load_matrix_sync(b[j], Bs + kk * LDB + wn * WN + j * 16, LDB);
        #pragma unroll
        for (int i = 0; i < NI; ++i)
            #pragma unroll
            for (int j = 0; j < NJ; ++j)
                nvcuda::wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
}
}  // namespace gemm_tile

__global__ void __launch_bounds__(gemm_tile::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                                const __half* __restrict__ B,
                                                                float* __restrict__ C,
                                                                int M, int N, int K) {
    using namespace gemm_tile;
    extern __shared__ __align__(128) char smem[];
    __half* As = reinterpret_cast<__half*>(smem);
    __half* Bs = As + STAGES * ASZ;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    FragA a[NI];
    FragB b[NJ];
    FragC acc[NI][NJ];
    #pragma unroll
    for (int i = 0; i < NI; ++i)
        #pragma unroll
        for (int j = 0; j < NJ; ++j) nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);

    // 16-byte cp.async needs 16-byte aligned source rows: requires K and N
    // multiples of 8 and aligned base pointers. Otherwise use scalar fills.
    const bool fast = ((K & 7) == 0) && ((N & 7) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(A) & 15u) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(B) & 15u) == 0);

    if (fast) {
        #pragma unroll
        for (int p = 0; p < STAGES - 1; ++p) {
            async_load_stage(A, B, As + p * ASZ, Bs + p * BSZ, bm, bn, p * BK, M, N, K, tid);
            __pipeline_commit();
        }
        int stage = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            __pipeline_wait_prior(STAGES - 2);
            __syncthreads();
            const int nxt = (stage + STAGES - 1) & (STAGES - 1);
            async_load_stage(A, B, As + nxt * ASZ, Bs + nxt * BSZ, bm, bn,
                             k0 + (STAGES - 1) * BK, M, N, K, tid);
            __pipeline_commit();
            mma_tile(As + stage * ASZ, Bs + stage * BSZ, wm, wn, a, b, acc);
            stage = (stage + 1) & (STAGES - 1);
        }
        __pipeline_wait_prior(0);
    } else {
        const __half zero = __float2half(0.0f);
        for (int k0 = 0; k0 < K; k0 += BK) {
            __syncthreads();
            for (int e = tid; e < BM * BK; e += THREADS) {
                const int r = e / BK, c = e % BK, gr = bm + r, gc = k0 + c;
                As[r * LDA + c] = (gr < M && gc < K) ? A[static_cast<std::size_t>(gr) * K + gc] : zero;
            }
            for (int e = tid; e < BK * BN; e += THREADS) {
                const int r = e / BN, c = e % BN, gr = k0 + r, gc = bn + c;
                Bs[r * LDB + c] = (gr < K && gc < N) ? B[static_cast<std::size_t>(gr) * N + gc] : zero;
            }
            __syncthreads();
            mma_tile(As, Bs, wm, wn, a, b, acc);
        }
    }

    __syncthreads();  // no warp may still be reading a stage before the epilogue reuses it
    float* Cs = reinterpret_cast<float*>(smem) + warp * 256;
    const bool cvec = ((N & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(C) & 15u) == 0);
    #pragma unroll
    for (int i = 0; i < NI; ++i) {
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            nvcuda::wmma::store_matrix_sync(Cs, acc[i][j], 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
            const int r0 = bm + wm * WM + i * 16;
            const int c0 = bn + wn * WN + j * 16;
            if (cvec) {
                #pragma unroll
                for (int e = lane; e < 64; e += 32) {
                    const int rr = e >> 2, q = (e & 3) << 2;
                    const int r = r0 + rr, c = c0 + q;
                    if (r < M && c + 3 < N) {
                        const float4 v = *reinterpret_cast<const float4*>(Cs + (rr << 4) + q);
                        *reinterpret_cast<float4*>(C + static_cast<std::size_t>(r) * N + c) = v;
                    } else if (r < M) {
                        for (int t = 0; t < 4; ++t) {
                            const int cc = c + t;
                            if (cc < N) C[static_cast<std::size_t>(r) * N + cc] = Cs[(rr << 4) + q + t];
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int e = lane; e < 256; e += 32) {
                    const int r = r0 + (e >> 4), c = c0 + (e & 15);
                    if (r < M && c < N) C[static_cast<std::size_t>(r) * N + c] = Cs[e];
                }
            }
            __syncwarp();
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    using namespace gemm_tile;
    static bool smem_ready = false;
    if (!smem_ready) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        smem_ready = true;
    }
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, 1);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
}
