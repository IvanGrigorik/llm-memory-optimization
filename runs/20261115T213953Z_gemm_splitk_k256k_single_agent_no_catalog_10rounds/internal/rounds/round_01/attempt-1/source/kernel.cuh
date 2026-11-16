// FP16 x FP16 -> FP32 GEMM, one fixed shape (M=1024,N=1024,K=262144), tensor cores.
// Rewritten: 128x128 tiles with a 2-way K-split (128 blocks ~ 1 per SM), 3-stage
// cp.async pipeline (16-byte vector copies), conflict-free padded shared tiles,
// WMMA m16n16k16 math, and a split-K reduction via global fp32 reductions.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;
constexpr int STAGES = 3;
constexpr int SPLIT = 2;                 // K split -> 8*8*2 = 128 blocks
constexpr int KP = K / SPLIT;            // 131072 per block
constexpr int NUM_K = KP / BK;           // 4096 stages
constexpr int ASTRIDE = BK + 8;          // 40 halves = 80 B  (16B aligned, conflict free)
constexpr int BSTRIDE = BN + 8;          // 136 halves = 272 B (16B aligned, conflict free)
constexpr int A_HALVES = STAGES * BM * ASTRIDE;
constexpr int B_HALVES = STAGES * BK * BSTRIDE;
constexpr int SMEM_BYTES = (A_HALVES + B_HALVES) * 2;   // 56832
}  // namespace gk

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
    const int wn = warp & 3;    // 0..3 -> 32 cols per warp

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kbase = blockIdx.z * KP;

    // copy index sets: A = 128 rows x 4 chunks, B = 32 rows x 16 chunks
    const int a_r0 = tid >> 2, a_c0 = (tid & 3) * 8;
    const int a_r1 = a_r0 + 64;
    const int b_r0 = tid >> 4, b_c0 = (tid & 15) * 8;
    const int b_r1 = b_r0 + 16;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // ---- prologue: fill STAGES-1 buffers ----
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const int k0 = kbase + s * BK;
        const int ab = s * BM * ASTRIDE, bb = s * BK * BSTRIDE;
        cp_async16((unsigned)__cvta_generic_to_shared(&As[ab + a_r0 * ASTRIDE + a_c0]),
                   A + (std::size_t)(bm + a_r0) * K + k0 + a_c0);
        cp_async16((unsigned)__cvta_generic_to_shared(&As[ab + a_r1 * ASTRIDE + a_c0]),
                   A + (std::size_t)(bm + a_r1) * K + k0 + a_c0);
        cp_async16((unsigned)__cvta_generic_to_shared(&Bs[bb + b_r0 * BSTRIDE + b_c0]),
                   B + (std::size_t)(k0 + b_r0) * N + bn + b_c0);
        cp_async16((unsigned)__cvta_generic_to_shared(&Bs[bb + b_r1 * BSTRIDE + b_c0]),
                   B + (std::size_t)(k0 + b_r1) * N + bn + b_c0);
        cp_async_commit();
    }

    int stg = 0;
    for (int kk = 0; kk < NUM_K; ++kk) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        // prefetch stage (kk + STAGES - 1) into buffer (kk-1)%STAGES (free: compute done)
        const int nxt = kk + STAGES - 1;
        int sn = stg + STAGES - 1;
        if (sn >= STAGES) sn -= STAGES;
        if (nxt < NUM_K) {
            const int k0 = kbase + nxt * BK;
            const int ab = sn * BM * ASTRIDE, bb = sn * BK * BSTRIDE;
            cp_async16((unsigned)__cvta_generic_to_shared(&As[ab + a_r0 * ASTRIDE + a_c0]),
                       A + (std::size_t)(bm + a_r0) * K + k0 + a_c0);
            cp_async16((unsigned)__cvta_generic_to_shared(&As[ab + a_r1 * ASTRIDE + a_c0]),
                       A + (std::size_t)(bm + a_r1) * K + k0 + a_c0);
            cp_async16((unsigned)__cvta_generic_to_shared(&Bs[bb + b_r0 * BSTRIDE + b_c0]),
                       B + (std::size_t)(k0 + b_r0) * N + bn + b_c0);
            cp_async16((unsigned)__cvta_generic_to_shared(&Bs[bb + b_r1 * BSTRIDE + b_c0]),
                       B + (std::size_t)(k0 + b_r1) * N + bn + b_c0);
        }
        cp_async_commit();

        const __half* Ab = As + stg * BM * ASTRIDE;
        const __half* Bb = Bs + stg * BK * BSTRIDE;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                wmma::load_matrix_sync(fa[i], Ab + (wm * 64 + i * 16) * ASTRIDE + ks * 16, ASTRIDE);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(fb[j], Bb + (ks * 16) * BSTRIDE + wn * 32 + j * 16, BSTRIDE);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        stg = (stg + 1 == STAGES) ? 0 : stg + 1;
    }

    cp_async_wait<0>();
    __syncthreads();

    // ---- epilogue: split-K reduction into C (C pre-zeroed by the host) ----
    float* Cs = reinterpret_cast<float*>(smem_raw);   // 8 warps * 256 floats = 8 KB
    float* buf = Cs + warp * 256;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(buf, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r0 = bm + wm * 64 + i * 16;
            const int c0 = bn + wn * 32 + j * 16;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int idx = lane + q * 32;          // float4 index 0..63
                const int rr = idx >> 2;
                const int cc = (idx & 3) << 2;
                float* p = C + (std::size_t)(r0 + rr) * N + (c0 + cc);
                const float4 v = *reinterpret_cast<const float4*>(&buf[rr * 16 + cc]);
                atomicAdd(p + 0, v.x);
                atomicAdd(p + 1, v.y);
                atomicAdd(p + 2, v.z);
                atomicAdd(p + 3, v.w);
            }
            __syncwarp();
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool inited = false;
    if (!inited) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        inited = true;
    }
    cudaMemsetAsync(C, 0, (std::size_t)M * N * sizeof(float), stream);
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
