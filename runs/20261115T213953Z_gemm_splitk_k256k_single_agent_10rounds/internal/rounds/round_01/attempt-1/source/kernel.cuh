// FP16 x FP16 -> FP32 tensor-core GEMM for the single shape M=N=1024, K=262144.
// 128x128x32 CTA tile, 8 warps (2x4 -> 64x32 warp tile), 4-stage cp.async pipeline,
// padded shared tiles (conflict-free ldmatrix), split-K=2 so ~all 142 SMs are busy.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;              // only shape handled
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;                                // 8 warps
constexpr int WARP_GRID_M = 2, WARP_GRID_N = 4;
constexpr int WARP_M = BM / WARP_GRID_M;                    // 64
constexpr int WARP_N = BN / WARP_GRID_N;                    // 32
constexpr int M_FRAGS = WARP_M / 16;                        // 4
constexpr int N_FRAGS = WARP_N / 16;                        // 2
constexpr int STAGES = 4;
constexpr int SPLITK = 2;
constexpr int PAD = 8;                                      // 80 B row stride: 32 banks / 8 rows
constexpr int AS_LD = BK + PAD;                             // 40 halfs
constexpr int BS_LD = BN + PAD;                             // 136 halfs
constexpr int KSTEPS = BK / 16;                             // 2
constexpr int A_STAGE = BM * AS_LD;                         // halfs per A stage
constexpr int B_STAGE = BK * BS_LD;                         // halfs per B stage
constexpr int EPI_LD = BN + 8;                              // float stride in the epilogue tile
constexpr int PIPE_BYTES = STAGES * (A_STAGE + B_STAGE) * 2;
constexpr int EPI_BYTES = BM * EPI_LD * 4;
constexpr int SMEM_BYTES = (PIPE_BYTES > EPI_BYTES ? PIPE_BYTES : EPI_BYTES) + 32;
constexpr int K_PER_BLOCK = K / SPLITK;                     // 131072
constexpr int TILES = K_PER_BLOCK / BK;                     // 4096
constexpr int ACHUNKS = BM * (BK / 8);                      // 16B chunks of the A tile
constexpr int BCHUNKS = BK * (BN / 8);                      // 16B chunks of the B tile
constexpr int CPR = ACHUNKS / THREADS;                      // copies per thread (2)
static_assert(ACHUNKS == BCHUNKS && ACHUNKS % THREADS == 0, "copy mapping");
}  // namespace gk

__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NN>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NN));
}
__device__ __forceinline__ void red_add_f32(float* p, float v) {
    asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p), "f"(v) : "memory");
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    const uintptr_t base_u = (reinterpret_cast<uintptr_t>(smem_raw) + 31u) & ~uintptr_t(31u);
    __half* const AsBase = reinterpret_cast<__half*>(base_u);
    __half* const BsBase = AsBase + STAGES * A_STAGE;
    float* const Cs = reinterpret_cast<float*>(base_u);  // reuses the pipeline buffers

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp / WARP_GRID_N;
    const int wn = warp % WARP_GRID_N;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int k_begin = blockIdx.z * K_PER_BLOCK;

    // Per-thread 16B copy descriptors (2 for A, 2 for B); only the k offset changes per stage.
    uint32_t a_s[CPR], b_s[CPR];
    const __half* a_g[CPR];
    const __half* b_g[CPR];
#pragma unroll
    for (int i = 0; i < CPR; ++i) {
        const int ia = tid + i * THREADS;
        const int ra = ia >> 2, ca = ia & 3;  // 4 x 16B per A row
        a_s[i] = static_cast<uint32_t>(__cvta_generic_to_shared(AsBase + ra * AS_LD + ca * 8));
        a_g[i] = A + static_cast<std::size_t>(bm + ra) * K + ca * 8;
        const int ib = tid + i * THREADS;
        const int rb = ib >> 4, cb = ib & 15;  // 16 x 16B per B row
        b_s[i] = static_cast<uint32_t>(__cvta_generic_to_shared(BsBase + rb * BS_LD + cb * 8));
        b_g[i] = B + static_cast<std::size_t>(rb) * N + bn + cb * 8;
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const int k0 = k_begin + s * BK;
#pragma unroll
        for (int i = 0; i < CPR; ++i) {
            cp_async_16(a_s[i] + static_cast<uint32_t>(s * A_STAGE * 2), a_g[i] + k0);
            cp_async_16(b_s[i] + static_cast<uint32_t>(s * B_STAGE * 2), b_g[i] + static_cast<std::size_t>(k0) * N);
        }
        cp_commit();
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[M_FRAGS][N_FRAGS];
#pragma unroll
    for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[M_FRAGS];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[N_FRAGS];

    int stage = 0;
    for (int kb = 0; kb < TILES; ++kb) {
        cp_wait<STAGES - 2>();
        __syncthreads();

        const __half* As = AsBase + stage * A_STAGE;
        const __half* Bs = BsBase + stage * B_STAGE;
#pragma unroll
        for (int kk = 0; kk < KSTEPS; ++kk) {
#pragma unroll
            for (int i = 0; i < M_FRAGS; ++i)
                wmma::load_matrix_sync(af[i], As + (wm * WARP_M + i * 16) * AS_LD + kk * 16, AS_LD);
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j)
                wmma::load_matrix_sync(bf[j], Bs + (kk * 16) * BS_LD + wn * WARP_N + j * 16, BS_LD);
#pragma unroll
            for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
                for (int j = 0; j < N_FRAGS; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }

        // Prefetch k-tile kb+STAGES-1 into the buffer freed at the top-of-loop barrier.
        const int nk = kb + STAGES - 1;
        if (nk < TILES) {
            const int nstage = (stage + STAGES - 1) & (STAGES - 1);
            const int k0 = k_begin + nk * BK;
#pragma unroll
            for (int i = 0; i < CPR; ++i) {
                cp_async_16(a_s[i] + static_cast<uint32_t>(nstage * A_STAGE * 2), a_g[i] + k0);
                cp_async_16(b_s[i] + static_cast<uint32_t>(nstage * B_STAGE * 2),
                            b_g[i] + static_cast<std::size_t>(k0) * N);
            }
        }
        cp_commit();
        stage = (stage + 1) & (STAGES - 1);
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j)
            wmma::store_matrix_sync(Cs + (wm * WARP_M + i * 16) * EPI_LD + (wn * WARP_N + j * 16),
                                    acc[i][j], EPI_LD, wmma::mem_row_major);
    __syncthreads();

    // Coalesced float4 read-back of the block tile, scattered as global float reductions.
#pragma unroll
    for (int t = 0; t < (BM * BN) / (THREADS * 4); ++t) {
        const int e = (t * THREADS + tid) * 4;
        const int r = e >> 7;  // / BN
        const int c = e & 127;
        const float4 v = *reinterpret_cast<const float4*>(Cs + r * EPI_LD + c);
        float* dst = C + static_cast<std::size_t>(bm + r) * N + bn + c;
        red_add_f32(dst + 0, v.x);
        red_add_f32(dst + 1, v.y);
        red_add_f32(dst + 2, v.z);
        red_add_f32(dst + 3, v.w);
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool inited = false;
    if (!inited) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        inited = true;
    }
    cudaMemsetAsync(C, 0, sizeof(float) * M * N, stream);  // split-K partials are reduced with red.add
    const dim3 grid(N / BN, M / BM, SPLITK);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
