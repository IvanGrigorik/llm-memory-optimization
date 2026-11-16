// Round 1 rewrite of the baseline WMMA GEMM for the single fixed shape
// M=1024, N=1024, K=262144.  Changes vs round 0:
//   * 128x128x32 block tile (8 warps, 32x64 warp tile) instead of 64x64x16
//   * 3-stage cp.async pipeline with 16-byte vectorised global->shared copies,
//     so the global loads overlap the tensor-core math (no exposed load latency)
//   * shared tiles padded by 8 halves (80 B / 272 B row stride) so the ldmatrix
//     reads inside wmma::load_matrix_sync are bank-conflict free
//   * split-K over 2 block groups (128 blocks) reduced with FP32 global atomics,
//     so the grid fills the 142 SMs
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;   // the only shape handled here
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;                    // 8 warps
constexpr int WM = 4, WN = 2;                   // warp grid 4 x 2
constexpr int WTM = BM / WM;                    // 32 rows per warp
constexpr int WTN = BN / WN;                    // 64 cols per warp
constexpr int MF = WTM / 16;                    // 2 a-fragments
constexpr int NF = WTN / 16;                    // 4 b-fragments
constexpr int SPLIT = 2;                        // split-K groups
constexpr int KD = K / SPLIT;
constexpr int KTILES = KD / BK;
constexpr int STAGES = 3;                       // cp.async pipeline depth
constexpr int LDA = BK + 8;                     // 40 halves = 80 B  (bank skew)
constexpr int LDB = BN + 8;                     // 136 halves = 272 B
constexpr int ASZ = BM * LDA;                   // halves per A stage
constexpr int BSZ = BK * LDB;                   // halves per B stage
constexpr int SMEM_HALVES = STAGES * (ASZ + BSZ);
constexpr int SMEM_BYTES = SMEM_HALVES * static_cast<int>(sizeof(__half));
constexpr int SMEM_BYTES_PAD = SMEM_BYTES + 32; // slack for manual 32B alignment
static_assert(M % BM == 0 && N % BN == 0 && K % (SPLIT * BK) == 0, "shape/tile mismatch");
static_assert(SMEM_BYTES_PAD <= 101376, "shared memory budget");
static_assert((ASZ * 2) % 32 == 0 && (BSZ * 2) % 32 == 0, "stage base must stay 32B aligned");
}  // namespace gemm_cfg

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int NW>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(NW)); }

// C[M,N] = A[M,K] * B[K,N], row-major.  Each block owns a 128x128 tile of C and a
// contiguous K/SPLIT slab of the reduction; the SPLIT partial tiles are combined
// with FP32 atomicAdd (C is zeroed by the launcher on the same stream).
__global__ void __launch_bounds__(gemm_cfg::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_cfg;

    extern __shared__ char smem_raw[];
    __half* smem = reinterpret_cast<__half*>((reinterpret_cast<std::uintptr_t>(smem_raw) + 31u) &
                                             ~static_cast<std::uintptr_t>(31u));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kb0 = blockIdx.z * KD;

    // 16-byte copy coordinates: A tile = 128 rows x 32 halves (4 chunks/row),
    // B tile = 32 rows x 128 halves (16 chunks/row). 256 threads -> 2 chunks each.
    const int ar0 = tid >> 2, ac0 = (tid & 3) << 3;
    const int ar1 = (tid + THREADS) >> 2, ac1 = ((tid + THREADS) & 3) << 3;
    const int br0 = tid >> 4, bc0 = (tid & 15) << 3;
    const int br1 = (tid + THREADS) >> 4, bc1 = ((tid + THREADS) & 15) << 3;

    const size_t aOff0 = static_cast<size_t>(ar0) * K + ac0;
    const size_t aOff1 = static_cast<size_t>(ar1) * K + ac1;
    const size_t bOff0 = static_cast<size_t>(br0) * N + bc0;
    const size_t bOff1 = static_cast<size_t>(br1) * N + bc1;

    const __half* Aglob = A + static_cast<size_t>(bm) * K;
    const __half* Bglob = B + bn;

    auto issue = [&](int stage, int kb) {
        __half* as = smem + stage * ASZ;
        __half* bs = smem + STAGES * ASZ + stage * BSZ;
        const size_t kbA = static_cast<size_t>(kb);
        const size_t kbB = static_cast<size_t>(kb) * N;
        cp_async16(as + ar0 * LDA + ac0, Aglob + aOff0 + kbA);
        cp_async16(as + ar1 * LDA + ac1, Aglob + aOff1 + kbA);
        cp_async16(bs + br0 * LDB + bc0, Bglob + bOff0 + kbB);
        cp_async16(bs + br1 * LDB + bc1, Bglob + bOff1 + kbB);
    };

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[MF];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[NF];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MF][NF];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < NF; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: STAGES-1 tiles in flight
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue(s, kb0 + s * BK);
        cp_async_commit();
    }

    for (int t = 0; t < KTILES; ++t) {
        cp_async_wait<STAGES - 2>();   // tile t is resident
        __syncthreads();
        const int nt = t + STAGES - 1;
        if (nt < KTILES) issue(nt % STAGES, kb0 + nt * BK);
        cp_async_commit();

        const int stage = t % STAGES;
        const __half* as = smem + stage * ASZ;
        const __half* bs = smem + STAGES * ASZ + stage * BSZ;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
#pragma unroll
            for (int i = 0; i < MF; ++i)
                wmma::load_matrix_sync(a[i], as + (wm * WTM + i * 16) * LDA + kk, LDA);
#pragma unroll
            for (int j = 0; j < NF; ++j)
                wmma::load_matrix_sync(b[j], bs + kk * LDB + wn * WTN + j * 16, LDB);
#pragma unroll
            for (int i = 0; i < MF; ++i)
#pragma unroll
                for (int j = 0; j < NF; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }

    cp_async_wait<0>();
    __syncthreads();   // shared memory is recycled as the epilogue staging buffer

    float* mine = reinterpret_cast<float*>(smem) + warp * 256;
    const int rbase = bm + wm * WTM;
    const int cbase = bn + wn * WTN;
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < NF; ++j) {
            wmma::store_matrix_sync(mine, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r0 = rbase + i * 16;
            const int c0 = cbase + j * 16;
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int e = lane + it * 32;
                atomicAdd(C + static_cast<size_t>(r0 + (e >> 4)) * N + (c0 + (e & 15)), mine[e]);
            }
            __syncwarp();
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES_PAD);
        attr_set = true;
    }
    // split-K partials are combined with atomics, so C must start at zero
    cudaMemsetAsync(C, 0, static_cast<size_t>(M) * N * sizeof(float), stream);
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES_PAD, stream>>>(A, B, C);
}
