// FP16 x FP16 -> FP32 GEMM, one fixed shape (M=1024,N=1024,K=262144), tensor cores.
// Round 8: stream-K. 128 blocks on 142 SMs left 10% of the machine idle for the whole
// kernel. The 32 tiles x 8192 k-steps = 262144 work units are now partitioned evenly
// across one block per SM, so each block does 1846 units instead of 2048 (-10% on the
// critical path). A block covers at most two tiles; each tile segment's partial tile is
// reduced with fp32 atomics into a pre-zeroed C, so no workspace or counters are needed.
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
constexpr int NCOL = N / BN;             // 4 column tiles
constexpr int NROW = M / BM;             // 8 row tiles
constexpr int NTILES = NROW * NCOL;      // 32
constexpr int NUM_K_FULL = K / BK;       // 8192 k-steps per tile
constexpr int TOTAL_UNITS = NTILES * NUM_K_FULL;   // 262144
constexpr int ASTRIDE = BK + 8;          // 40 halves = 80 B   (16B aligned, conflict free)
constexpr int BSTRIDE = BN + 8;          // 264 halves = 528 B (16B aligned, conflict free)
constexpr int A_HALVES = STAGES * BM * ASTRIDE;
constexpr int B_HALVES = STAGES * BK * BSTRIDE;
constexpr int SMEM_BYTES = (A_HALVES + B_HALVES) * 2;   // 81408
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
    const int wn = warp & 3;    // 0..3 -> 64 cols per warp

    // A: 512 chunks (2 per thread); B: 1024 chunks (4 per thread)
    const int a_row = tid >> 2, a_col = (tid & 3) * 8;    // a_row 0..63
    const int b_row = tid >> 5, b_col = (tid & 31) * 8;   // b_row 0..7

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][4];

    float* buf = reinterpret_cast<float*>(smem_raw) + warp * 256;   // 8 KB epilogue staging

    const int nb   = (int)gridDim.x;
    const int blk  = (int)blockIdx.x;
    const int uend = (int)((long long)(blk + 1) * TOTAL_UNITS / nb);

    int u = (int)((long long)blk * TOTAL_UNITS / nb);
    while (u < uend) {
        const int tile  = u / NUM_K_FULL;
        const int tbase = tile * NUM_K_FULL;
        const int kk0   = u - tbase;
        const int rem   = uend - tbase;
        const int kk1   = rem < NUM_K_FULL ? rem : NUM_K_FULL;
        const int nk    = kk1 - kk0;
        const int bm    = (tile / NCOL) * BM;
        const int bn    = (tile % NCOL) * BN;

#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

        __syncthreads();   // previous segment fully done with As/Bs

        auto issue = [&](int s, int kstep) {
            const int k0 = kstep * BK;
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
            if (s < nk) issue(s, kk0 + s);
            cp_async_commit();
        }

        int stg = 0;
        for (int t = 0; t < nk; ++t) {
            cp_async_wait<STAGES - 2>();
            __syncthreads();

            const int nxt = t + STAGES - 1;
            int sn = stg + STAGES - 1;
            if (sn >= STAGES) sn -= STAGES;
            if (nxt < nk) issue(sn, kk0 + nxt);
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

        // ---- flush this segment's partial tile into C ----
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::store_matrix_sync(buf, acc[i][j], 16, wmma::mem_row_major);
                __syncwarp();
                const int r0 = bm + wm * 64 + i * 16;
                const int c0 = bn + wn * 64 + j * 16;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int idx = lane + q * 32;
                    const int rr = idx >> 2;
                    const int cc = (idx & 3) << 2;
                    const float4 v = *reinterpret_cast<const float4*>(&buf[rr * 16 + cc]);
                    float* p = C + (std::size_t)(r0 + rr) * N + (c0 + cc);
                    atomicAdd(p + 0, v.x);
                    atomicAdd(p + 1, v.y);
                    atomicAdd(p + 2, v.z);
                    atomicAdd(p + 3, v.w);
                }
                __syncwarp();
            }

        u = tbase + kk1;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static int nsm = 0;
    if (nsm == 0) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || nsm <= 0)
            nsm = 142;
    }
    cudaMemsetAsync(C, 0, (std::size_t)M * N * sizeof(float), stream);
    gemm_kernel<<<nsm, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
