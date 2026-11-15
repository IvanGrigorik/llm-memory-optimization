#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstddef>

// Round 1: single fixed-shape FP16xFP16->FP32 GEMM. Changes vs. the seed:
//  * 128x128 C tile (was 64x64) with 8 warps of 32x64 -> reuse from shared memory
//  * 4-stage cp.async pipeline (was: sync scalar copy + __syncthreads every k-step)
//  * 16-byte vectorized global->shared copies (was: scalar __half loads)
//  * padded shared tiles (LD_A=BK+8, LD_B=BN+8) -> conflict-free ldmatrix
//  * grouped block rasterization so a wave of blocks shares A panels/B panels in L2
namespace gemm_opt {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 128, BK = 16;
constexpr int THREADS = 256;   // 8 warps
constexpr int STAGES = 4;      // cp.async pipeline depth
constexpr int LD_A = BK + 8;   // 24 halfs (48 B row stride -> all 32 banks hit evenly)
constexpr int LD_B = BN + 8;   // 136 halfs (272 B row stride)
constexpr int A_STAGE = BM * LD_A;
constexpr int B_STAGE = BK * LD_B;
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);  // 41984
constexpr int NUM_K = K / BK;
constexpr int GROUP_M = 16;    // tile rows per L2 rasterization group
constexpr int WM = 32, WN = 64;  // per-warp C tile, warps laid out 4 x 2
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
static_assert(SMEM_BYTES <= 48 * 1024, "must fit default per-block shared limit");
static_assert((M / BM) % GROUP_M == 0, "groups must divide the M tile count");
}  // namespace gemm_opt

// Stage one k-slice of A (128x16) and B (16x128) into padded shared tiles.
// Each of the 256 threads moves exactly one 16-byte chunk per matrix.
__device__ __forceinline__ void gmem_to_smem(__half* As, __half* Bs, const __half* __restrict__ A,
                                            const __half* __restrict__ B, int bm, int bn, int k0,
                                            int tid) {
    using namespace gemm_opt;
    {
        const int r = tid >> 1;           // 0..127 A rows
        const int c = (tid & 1) << 3;     // 0 or 8 halfs
        __pipeline_memcpy_async(As + r * LD_A + c, A + (std::size_t)(bm + r) * K + k0 + c, 16);
    }
    {
        const int r = tid >> 4;           // 0..15 k rows of B
        const int c = (tid & 15) << 3;    // 0..120 halfs
        __pipeline_memcpy_async(Bs + r * LD_B + c, B + (std::size_t)(k0 + r) * N + bn + c, 16);
    }
}

__global__ void __launch_bounds__(gemm_opt::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_opt;

    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_STAGE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1;   // 0..3
    const int wn = warp & 1;    // 0..1

    // Grouped rasterization: consecutive blocks fill GROUP_M tile-rows of C first,
    // so concurrently running blocks share A panels (same rows) and B panels (same cols).
    const int num_n = N / BN;
    const int bpg = GROUP_M * num_n;
    const int pid = blockIdx.x;
    const int gid = pid / bpg;
    const int idx = pid - gid * bpg;
    const int bm = (gid * GROUP_M + (idx % GROUP_M)) * BM;
    const int bn = (idx / GROUP_M) * BN;

    // Prologue: fill STAGES-1 stages.
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        gmem_to_smem(As + s * A_STAGE, Bs + s * B_STAGE, A, B, bm, bn, s * BK, tid);
        __pipeline_commit();
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    for (int k = 0; k < NUM_K; ++k) {
        __pipeline_wait_prior(STAGES - 2);  // keep STAGES-2 groups in flight
        __syncthreads();                    // stage k ready, and all warps done reading stage k-1

        const int buf = k & (STAGES - 1);
        __half* As_k = As + buf * A_STAGE;
        __half* Bs_k = Bs + buf * B_STAGE;

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            wmma::load_matrix_sync(a[i], As_k + (wm * WM + i * 16) * LD_A, LD_A);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wmma::load_matrix_sync(b[j], Bs_k + (wn * WN + j * 16), LD_B);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);

        const int nk = k + STAGES - 1;
        if (nk < NUM_K) {
            const int nb = nk & (STAGES - 1);
            gmem_to_smem(As + nb * A_STAGE, Bs + nb * B_STAGE, A, B, bm, bn, nk * BK, tid);
        }
        __pipeline_commit();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float* dst = C + (std::size_t)(bm + wm * WM + i * 16) * N + (bn + wn * WN + j * 16);
            wmma::store_matrix_sync(dst, acc[i][j], N, wmma::mem_row_major);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    const int blocks = (M / BM) * (N / BN);
    gemm_kernel<<<blocks, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
