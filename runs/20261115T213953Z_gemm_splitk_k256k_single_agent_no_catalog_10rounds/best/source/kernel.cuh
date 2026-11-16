// FP16 x FP16 -> FP32 GEMM, one fixed shape (M=1024,N=1024,K=262144), tensor cores.
// Round 10: same winning structure as round 9 (128x256 tile, 8 warps of 64x64,
// double-wide A tile so each A fetch is a clean 128 B, split-K=4 -> 128 blocks,
// 3-stage cp.async, atomics epilogue). Added: the A fragments are software-pipelined
// one k-sub-step ahead (fa[2][4], +32 regs -> ~236 of 256), so the ldmatrix latency
// that used to sit exposed at the top of every sub-step overlaps the previous
// sub-step's MMAs. B loads stay interleaved between the MMA groups.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;             // 8 warps, 2x4, 64x64 warp tile
constexpr int STAGES = 3;                // B stages
constexpr int NA = 2;                    // A super-buffers, each 2*BK k-halves wide
constexpr int SPLIT = 4;                 // -> 4*8*4 = 128 blocks
constexpr int KP = K / SPLIT;            // 65536
constexpr int NUM_K = KP / BK;           // 2048 k-steps (even)
constexpr int AST2 = 2 * BK + 8;         // 72 halves = 144 B (16B aligned, conflict free)
constexpr int BSTRIDE = BN + 8;          // 264 halves = 528 B (16B aligned, conflict free)
constexpr int A_HALVES = NA * BM * AST2;        // 18432
constexpr int B_HALVES = STAGES * BK * BSTRIDE; // 25344
constexpr int SMEM_BYTES = (A_HALVES + B_HALVES) * 2;   // 87552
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
    __half* As = reinterpret_cast<__half*>(smem_raw);   // [NA][BM][AST2]
    __half* Bs = As + A_HALVES;                         // [STAGES][BK][BSTRIDE]

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;   // 0..1 -> 64 rows per warp
    const int wn = warp & 3;    // 0..3 -> 64 cols per warp

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kbase = blockIdx.z * KP;

    // A: 1024 chunks of 16B per super-buffer (4 per thread, 8 threads per row)
    // B: 1024 chunks per stage (4 per thread, 32 threads per row)
    const int a_row = tid >> 3, a_col = (tid & 7) * 8;    // a_row 0..31
    const int b_row = tid >> 5, b_col = (tid & 31) * 8;   // b_row 0..7

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2][4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto issueA = [&](int ai, int j) {
        const int ab = ai * BM * AST2;
        const int koff = kbase + j * 64;                 // halves
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = a_row + r * 32;
            cp_async16((unsigned)__cvta_generic_to_shared(&As[ab + row * AST2 + a_col]),
                       A + (std::size_t)(bm + row) * K + koff + a_col);
        }
    };
    auto issueB = [&](int sb, int kstep) {
        const int bb = sb * BK * BSTRIDE;
        const int k0 = kstep * BK;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = b_row + r * 8;
            cp_async16((unsigned)__cvta_generic_to_shared(&Bs[bb + row * BSTRIDE + b_col]),
                       B + (std::size_t)(kbase + k0 + row) * N + bn + b_col);
        }
    };

    // prologue: A super-buffer 0 (k-steps 0,1) + B stage 0, then B stage 1
    issueA(0, 0);
    issueB(0, 0);
    cp_async_commit();
    issueB(1, 1);
    cp_async_commit();

    int stg = 0;
    for (int kk = 0; kk < NUM_K; ++kk) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        if ((kk & 1) == 0) {                             // fetch A super-buffer (kk/2 + 1)
            const int j = (kk >> 1) + 1;
            if (2 * j < NUM_K) issueA(j & 1, j);
        }
        if (kk + STAGES - 1 < NUM_K) issueB((kk + STAGES - 1) % STAGES, kk + STAGES - 1);
        cp_async_commit();

        const __half* Ab = As + ((kk >> 1) & 1) * BM * AST2;
        const __half* Bb = Bs + stg * BK * BSTRIDE;
        const int acol = (kk & 1) * 32;

        // software-pipeline the A fragments one sub-step ahead
#pragma unroll
        for (int i = 0; i < 4; ++i)
            wmma::load_matrix_sync(fa[0][i], Ab + (wm * 64 + i * 16) * AST2 + acol, AST2);
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            if (ks + 1 < BK / 16) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    wmma::load_matrix_sync(fa[(ks + 1) & 1][i],
                                           Ab + (wm * 64 + i * 16) * AST2 + acol + (ks + 1) * 16, AST2);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::load_matrix_sync(fb[j], Bb + (ks * 16) * BSTRIDE + wn * 64 + j * 16, BSTRIDE);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    wmma::mma_sync(acc[i][j], fa[ks & 1][i], fb[j], acc[i][j]);
            }
        }
        stg = (stg + 1 == STAGES) ? 0 : stg + 1;
    }

    cp_async_wait<0>();
    __syncthreads();

    // ---- epilogue: stage each 16x16 fragment through shared, reduce into C ----
    float* buf = reinterpret_cast<float*>(smem_raw) + warp * 256;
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
