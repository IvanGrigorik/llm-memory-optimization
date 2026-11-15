// FP16 x FP16 -> FP32 GEMM on tensor cores (mma.sync m16n8k16) with a cp.async pipeline.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cstddef>

namespace gemm_opt {
// 256x160 block tile, 16 warps (4 along M x 4 along N), warp tile 64x40.
constexpr int BM = 256, BN = 160, BK = 32, STAGES = 3, THREADS = 512;
constexpr int WM = 64, WN = 40;
constexpr int M_FRAG = WM / 16;   // 4
constexpr int N_FRAG = WN / 8;    // 5
constexpr int A_STRIDE = BK + 8;   // 40 halves (80 B): row padding -> conflict-free ldmatrix
constexpr int B_STRIDE = BN + 8;   // 168 halves (336 B)
constexpr int A_TILE = BM * A_STRIDE;
constexpr int B_TILE = BK * B_STRIDE;
constexpr int STAGE_HALVES = A_TILE + B_TILE;
constexpr int SMEM_BYTES = STAGES * STAGE_HALVES * (int)sizeof(__half);
constexpr int A_CPR = BK / 8;              // 16-B chunks per A row (4)
constexpr int B_CPR = BN / 8;              // 16-B chunks per B row (20)
constexpr int A_CHUNKS = BM * A_CPR;
constexpr int B_CHUNKS = BK * B_CPR;
constexpr int A_ITERS = (A_CHUNKS + THREADS - 1) / THREADS;
constexpr int B_ITERS = (B_CHUNKS + THREADS - 1) / THREADS;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async16_full(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm_x4_t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm_x2_t(uint32_t (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
}  // namespace gemm_opt

__global__ void __launch_bounds__(gemm_opt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
            int M, int N, int K) {
    using namespace gemm_opt;
    extern __shared__ __align__(128) char smem_raw[];
    __half* smem = reinterpret_cast<__half*>(smem_raw);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;   // 0..3  (64 rows each)
    const int warp_n = warp & 3;    // 0..3  (40 cols each)
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    float acc[M_FRAG][N_FRAG][4];
#pragma unroll
    for (int i = 0; i < M_FRAG; ++i)
#pragma unroll
        for (int j = 0; j < N_FRAG; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

    // Per-lane ldmatrix offsets (in halves) relative to the stage base.
    const int a_lane_off = (warp_m * WM + (lane & 15)) * A_STRIDE + ((lane >> 4) & 1) * 8;
    const int b_lane_off = (lane & 15) * B_STRIDE + warp_n * WN + ((lane >> 4) & 1) * 8;

    const int num_k = (K + BK - 1) / BK;

    auto load_tile = [&](int kt, int stage) {
        const int k0 = kt * BK;
        __half* As = smem + stage * STAGE_HALVES;
        __half* Bs = As + A_TILE;
        const bool a_full = (bm + BM <= M) && (k0 + BK <= K);
        const bool b_full = (k0 + BK <= K) && (bn + BN <= N);
#pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {  // A: 8 halves per 16-B chunk
            const int c = tid + i * THREADS;
            if (A_ITERS * THREADS == A_CHUNKS || c < A_CHUNKS) {
                const int r = c / A_CPR, cc = (c % A_CPR) * 8;
                const uint32_t dst = smem_u32(As + r * A_STRIDE + cc);
                if (a_full) {
                    cp_async16_full(dst, A + (std::size_t)(bm + r) * K + (k0 + cc));
                } else {
                    const int gm = bm + r, gk = k0 + cc;
                    int nb = 0;
                    if (gm < M) { const int rem = K - gk; nb = rem >= 8 ? 16 : (rem > 0 ? rem * 2 : 0); }
                    const __half* src = A + (std::size_t)(gm < M ? gm : M - 1) * K + (gk < K ? gk : K - 1);
                    cp_async16(dst, src, nb);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITERS; ++i) {  // B: 8 halves per 16-B chunk
            const int c = tid + i * THREADS;
            if (B_ITERS * THREADS == B_CHUNKS || c < B_CHUNKS) {
                const int r = c / B_CPR, cc = (c % B_CPR) * 8;
                const uint32_t dst = smem_u32(Bs + r * B_STRIDE + cc);
                if (b_full) {
                    cp_async16_full(dst, B + (std::size_t)(k0 + r) * N + (bn + cc));
                } else {
                    const int gk = k0 + r, gn = bn + cc;
                    int nb = 0;
                    if (gk < K) { const int rem = N - gn; nb = rem >= 8 ? 16 : (rem > 0 ? rem * 2 : 0); }
                    const __half* src = B + (std::size_t)(gk < K ? gk : K - 1) * N + (gn < N ? gn : N - 1);
                    cp_async16(dst, src, nb);
                }
            }
        }
    };

    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) load_tile(s, s);
        cp_async_commit();
    }

    for (int kt = 0; kt < num_k; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int pf = kt + STAGES - 1;
        if (pf < num_k) load_tile(pf, pf % STAGES);
        cp_async_commit();

        const int stage = kt % STAGES;
        const __half* As = smem + stage * STAGE_HALVES;
        const __half* Bs = As + A_TILE;
        const uint32_t asb = smem_u32(As) + a_lane_off * 2;
        const uint32_t bsb = smem_u32(Bs) + b_lane_off * 2;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            // B fragments for this k16 step: 5 n-tiles = two x4 pairs + one x2.
            uint32_t b01[4], b23[4], b4[2];
            const uint32_t boff = kk * 16 * B_STRIDE * 2;
            ldm_x4_t(b01, bsb + boff);
            ldm_x4_t(b23, bsb + boff + 32);
            ldm_x2_t(b4, bsb + boff + 64);
#pragma unroll
            for (int i = 0; i < M_FRAG; ++i) {
                uint32_t a[4];
                ldm_x4(a, asb + (i * 16 * A_STRIDE + kk * 16) * 2);
#pragma unroll
                for (int j = 0; j < N_FRAG; ++j) {
                    const uint32_t b0 = (j < 2) ? b01[2 * j] : (j < 4 ? b23[2 * (j - 2)] : b4[0]);
                    const uint32_t b1 = (j < 2) ? b01[2 * j + 1] : (j < 4 ? b23[2 * (j - 2) + 1] : b4[1]);
                    mma16816(acc[i][j], a, b0, b1);
                }
            }
        }
    }

    // Epilogue: each accumulator fragment writes two float2 rows directly to C.
    const int row0 = bm + warp_m * WM + (lane >> 2);
    const int col0 = bn + warp_n * WN + (lane & 3) * 2;
#pragma unroll
    for (int i = 0; i < M_FRAG; ++i)
#pragma unroll
        for (int j = 0; j < N_FRAG; ++j) {
            const int r = row0 + i * 16, c = col0 + j * 8;
            if (r < M && c < N)
                *reinterpret_cast<float2*>(C + (std::size_t)r * N + c) =
                    make_float2(acc[i][j][0], acc[i][j][1]);
            if (r + 8 < M && c < N)
                *reinterpret_cast<float2*>(C + (std::size_t)(r + 8) * N + c) =
                    make_float2(acc[i][j][2], acc[i][j][3]);
        }
}

// ---------------------------------------------------------------------------
// Generic fallback (any M, N, K, unaligned leading dimensions): scalar-load WMMA.
namespace gemm_fb {
constexpr int BM = 64, BN = 64, BK = 16, THREADS = 128;
}

__global__ void __launch_bounds__(gemm_fb::THREADS)
gemm_kernel_generic(const __half* __restrict__ A, const __half* __restrict__ B,
                    float* __restrict__ C, int M, int N, int K) {
    using namespace nvcuda;
    using namespace gemm_fb;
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
            As[r][c] = (gr < M && gc < K) ? A[(std::size_t)gr * K + gc] : zero;
        }
        for (int e = tid; e < BK * BN; e += THREADS) {
            const int r = e / BN, c = e % BN, gr = k0 + r, gc = bn + c;
            Bs[r][c] = (gr < K && gc < N) ? B[(std::size_t)gr * N + gc] : zero;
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
                if (r < M && c < N) C[(std::size_t)r * N + c] = Cs[warp][e / 16][e % 16];
            }
            __syncwarp();
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K,
                        cudaStream_t stream) {
    using namespace gemm_opt;
    const bool aligned = (K % 8 == 0) && (N % 8 == 0) &&
                         ((reinterpret_cast<uintptr_t>(A) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(B) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(C) & 7) == 0);
    if (M > 0 && N > 0 && K > 0 && aligned) {
        static bool attr_done = false;
        if (!attr_done) {
            cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            attr_done = true;
        }
        const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
    } else if (M > 0 && N > 0) {
        const dim3 grid((N + gemm_fb::BN - 1) / gemm_fb::BN, (M + gemm_fb::BM - 1) / gemm_fb::BM);
        gemm_kernel_generic<<<grid, gemm_fb::THREADS, 0, stream>>>(A, B, C, M, N, K);
    }
}
