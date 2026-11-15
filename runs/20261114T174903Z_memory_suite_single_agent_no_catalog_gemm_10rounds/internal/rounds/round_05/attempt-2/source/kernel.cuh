// Pipelined FP16xFP16->FP32 tensor-core GEMM. Only this file changes.
// Fast path: 128x256x32 block tile, 3-stage cp.async pipeline, padded strides
// (bank-conflict-free ldmatrix), 8 warps of 64x64 warp tiles built from raw
// mma.sync.m16n8k16 + ldmatrix. Raw fragments cost 32 registers (vs 64 with
// wmma), so the next k-substep's fragments load while the current ones feed
// the tensor pipe.
// Generic path (K or N not a multiple of 8): scalar-load WMMA fallback tile.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gk {
constexpr int BM = 128, BN = 256, BK = 32, STAGES = 3, THREADS = 256;
constexpr int AS_LD = BK + 8;                              // 40 halves
constexpr int BS_LD = BN + 8;                              // 264 halves
constexpr int AS_HALVES = BM * AS_LD;                      // 5120
constexpr int BS_HALVES = BK * BS_LD;                      // 8448
constexpr int STAGE_BYTES = (AS_HALVES + BS_HALVES) * 2;   // 27136
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;           // 81408
constexpr int WM = 64, WN = 64;                            // warp tile, 2x4 warps
constexpr int EPI_LD = 20;                                 // scratch row stride (floats)
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// A fragment for m16n8k16: 4 regs = 8 halves of a 16x16 block at (base, k)
__device__ __forceinline__ void ldmA(uint32_t (&r)[4], const __half* base) {
    const int lane = threadIdx.x & 31;
    const int row = (lane < 16) ? lane : (lane - 16);
    const int koff = (lane < 16) ? 0 : 8;
    const __half* p = base + row * gk::AS_LD + koff;
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

// B fragments for two adjacent 8-wide n-blocks of a 16x16 (k x n) block
__device__ __forceinline__ void ldmB(uint32_t (&r)[4], const __half* base) {
    const int lane = threadIdx.x & 31;
    const int koff = (lane < 16) ? lane : (lane - 16);
    const int noff = (lane < 16) ? 0 : 8;
    const __half* p = base + koff * gk::BS_LD + noff;
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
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
        constexpr int BCHUNKS = BK * (BN / 8);                 // 1024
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
    using namespace gk;
    extern __shared__ __align__(16) char smem[];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int num_k = (K + BK - 1) / BK;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) load_tiles(smem, s, s * BK, A, B, M, N, K, bm, bn, tid);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (int kt = 0; kt < num_k; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
        const int st = kt % STAGES;
        const __half* As = reinterpret_cast<const __half*>(smem + st * STAGE_BYTES);
        const __half* Bs = As + AS_HALVES;
        const __half* Ab = As + (wm * WM) * AS_LD;
        const __half* Bb = Bs + wn * WN;

        // substep 0 fragments: issued before the barrier so it hides their latency
        uint32_t fa[4][4], fb[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) ldmA(fa[i], Ab + i * 16 * AS_LD);
        #pragma unroll
        for (int p = 0; p < 4; ++p) ldmB(fb[p], Bb + p * 16);

        __syncthreads();
        const int pf = kt + STAGES - 1;
        if (pf < num_k) load_tiles(smem, pf % STAGES, pf * BK, A, B, M, N, K, bm, bn, tid);
        asm volatile("cp.async.commit_group;\n" ::);

        #pragma unroll
        for (int s2 = 0; s2 < BK / 16; ++s2) {
            if (s2 == 0) {
                // prefetch substep 1 while substep 0 feeds the tensor pipe
                uint32_t ga[4][4], gb[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) ldmA(ga[i], Ab + i * 16 * AS_LD + 16);
                #pragma unroll
                for (int p = 0; p < 4; ++p) ldmB(gb[p], Bb + 16 * BS_LD + p * 16);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        mma16816(acc[i][2 * p], fa[i], &fb[p][0]);
                        mma16816(acc[i][2 * p + 1], fa[i], &fb[p][2]);
                    }
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) fa[i][e] = ga[i][e];
                #pragma unroll
                for (int p = 0; p < 4; ++p)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) fb[p][e] = gb[p][e];
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        mma16816(acc[i][2 * p], fa[i], &fb[p][0]);
                        mma16816(acc[i][2 * p + 1], fa[i], &fb[p][2]);
                    }
            }
        }
    }

    // epilogue: 16x16 float scratch per warp, float4 global stores
    __syncthreads();
    float* sc = reinterpret_cast<float*>(smem) + warp * (16 * EPI_LD);
    const int gid = lane >> 2, tig = (lane & 3) * 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            *reinterpret_cast<float2*>(sc + gid * EPI_LD + tig) =
                make_float2(acc[i][2 * p][0], acc[i][2 * p][1]);
            *reinterpret_cast<float2*>(sc + (gid + 8) * EPI_LD + tig) =
                make_float2(acc[i][2 * p][2], acc[i][2 * p][3]);
            *reinterpret_cast<float2*>(sc + gid * EPI_LD + 8 + tig) =
                make_float2(acc[i][2 * p + 1][0], acc[i][2 * p + 1][1]);
            *reinterpret_cast<float2*>(sc + (gid + 8) * EPI_LD + 8 + tig) =
                make_float2(acc[i][2 * p + 1][2], acc[i][2 * p + 1][3]);
            __syncwarp();
            const int r0 = bm + wm * WM + i * 16, c0 = bn + wn * WN + p * 16;
            #pragma unroll
            for (int e = lane; e < 64; e += 32) {
                const int rr = e >> 2, cc = (e & 3) * 4;
                const int gr = r0 + rr, gc = c0 + cc;
                if (gr < M && gc < N)
                    *reinterpret_cast<float4*>(C + (std::size_t)gr * N + gc) =
                        *reinterpret_cast<const float4*>(sc + rr * EPI_LD + cc);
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
