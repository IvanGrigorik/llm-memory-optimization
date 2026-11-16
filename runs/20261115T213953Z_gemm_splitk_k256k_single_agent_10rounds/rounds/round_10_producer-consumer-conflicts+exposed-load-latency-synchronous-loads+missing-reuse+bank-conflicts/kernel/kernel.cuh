// FP16 x FP16 -> FP32 tensor-core GEMM for the single shape M=N=1024, K=262144.
// 128x256x32 CTA tile, 8 warps (2x4 -> 64x64 warp tile), 3-stage cp.async pipeline,
// padded shared tiles (conflict-free ldmatrix), split-K=4 -> 128 lockstep blocks.
// A uses cp.async.ca (a 128 B line holds two consecutive k-tiles of the same A row, so
// every second A fetch is an L1 hit). The six per-thread copies are spread over three
// points of the iteration (2 A right after the barrier, 2 B after k-step 0, 2 B after
// k-step 1) so the LSU global queue never takes a large burst.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;             // only shape handled
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;                              // 8 warps
constexpr int WARP_GRID_M = 2, WARP_GRID_N = 4;
constexpr int WARP_M = BM / WARP_GRID_M;                  // 64
constexpr int WARP_N = BN / WARP_GRID_N;                  // 64
constexpr int M_FRAGS = WARP_M / 16;                      // 4
constexpr int N_FRAGS = WARP_N / 16;                      // 4
constexpr int STAGES = 3;
constexpr int SPLITK = 4;
constexpr int PAD = 8;                                    // 80 B / 528 B row strides: 32 banks / 8 rows
constexpr int AS_LD = BK + PAD;                           // 40 halfs
constexpr int BS_LD = BN + PAD;                           // 264 halfs
constexpr int A_STAGE = BM * AS_LD;                       // halfs per A stage
constexpr int B_STAGE = BK * BS_LD;                       // halfs per B stage
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * 2 + 32;
constexpr int K_PER_BLOCK = K / SPLITK;                   // 65536
constexpr int TILES = K_PER_BLOCK / BK;                   // 2048
constexpr int AC = BM * (BK / 8) / THREADS;               // A 16B copies per thread (2)
constexpr int BC = BK * (BN / 8) / THREADS;               // B 16B copies per thread (4)
constexpr int WS_FLOATS = SPLITK * M * N;
}  // namespace gk

__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_16_ca(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NN>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NN));
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    const uintptr_t base_u = (reinterpret_cast<uintptr_t>(smem_raw) + 31u) & ~uintptr_t(31u);
    __half* const AsBase = reinterpret_cast<__half*>(base_u);
    __half* const BsBase = AsBase + STAGES * A_STAGE;
    // C is the split-K workspace here; split z lives at C + z*M*N.
    float* const Wz = C + static_cast<std::size_t>(blockIdx.z) * (M * N);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp / WARP_GRID_N;
    const int wn = warp % WARP_GRID_N;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int k_begin = blockIdx.z * K_PER_BLOCK;

    uint32_t a_s[AC], b_s[BC];
    const __half* a_g[AC];
    const __half* b_g[BC];
#pragma unroll
    for (int i = 0; i < AC; ++i) {
        const int ia = tid + i * THREADS;
        const int ra = ia >> 2, ca = ia & 3;  // 4 x 16B per A row
        a_s[i] = static_cast<uint32_t>(__cvta_generic_to_shared(AsBase + ra * AS_LD + ca * 8));
        a_g[i] = A + static_cast<std::size_t>(bm + ra) * K + ca * 8;
    }
#pragma unroll
    for (int i = 0; i < BC; ++i) {
        const int ib = tid + i * THREADS;
        const int rb = ib >> 5, cb = ib & 31;  // 32 x 16B per B row
        b_s[i] = static_cast<uint32_t>(__cvta_generic_to_shared(BsBase + rb * BS_LD + cb * 8));
        b_g[i] = B + static_cast<std::size_t>(rb) * N + bn + cb * 8;
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const int k0 = k_begin + s * BK;
#pragma unroll
        for (int i = 0; i < AC; ++i)
            cp_async_16_ca(a_s[i] + static_cast<uint32_t>(s * A_STAGE * 2), a_g[i] + k0);
#pragma unroll
        for (int i = 0; i < BC; ++i)
            cp_async_16(b_s[i] + static_cast<uint32_t>(s * B_STAGE * 2), b_g[i] + static_cast<std::size_t>(k0) * N);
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

        // The buffer written by the prefetch below was released by the barrier above.
        const int nk = kb + STAGES - 1;
        const bool pf = (nk < TILES);
        const int nstage = (stage == 0) ? (STAGES - 1) : (stage - 1);
        const int k0 = k_begin + nk * BK;
        const uint32_t bso = static_cast<uint32_t>(nstage * B_STAGE * 2);
        const std::size_t bgk = static_cast<std::size_t>(k0) * N;

        if (pf) {
#pragma unroll
            for (int i = 0; i < AC; ++i)
                cp_async_16_ca(a_s[i] + static_cast<uint32_t>(nstage * A_STAGE * 2), a_g[i] + k0);
        }

        // k step 0
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i)
            wmma::load_matrix_sync(af[i], As + (wm * WARP_M + i * 16) * AS_LD, AS_LD);
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j)
            wmma::load_matrix_sync(bf[j], Bs + wn * WARP_N + j * 16, BS_LD);
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);

        if (pf) {
#pragma unroll
            for (int i = 0; i < BC / 2; ++i) cp_async_16(b_s[i] + bso, b_g[i] + bgk);
        }

        // k step 1
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i)
            wmma::load_matrix_sync(af[i], As + (wm * WARP_M + i * 16) * AS_LD + 16, AS_LD);
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j)
            wmma::load_matrix_sync(bf[j], Bs + 16 * BS_LD + wn * WARP_N + j * 16, BS_LD);
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);

        if (pf) {
#pragma unroll
            for (int i = BC / 2; i < BC; ++i) cp_async_16(b_s[i] + bso, b_g[i] + bgk);
        }
        cp_commit();
        stage = (stage + 1 == STAGES) ? 0 : (stage + 1);
    }

#pragma unroll
    for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
        for (int j = 0; j < N_FRAGS; ++j)
            wmma::store_matrix_sync(Wz + static_cast<std::size_t>(bm + wm * WARP_M + i * 16) * N +
                                        (bn + wn * WARP_N + j * 16),
                                    acc[i][j], N, wmma::mem_row_major);
}

// Sum the SPLITK partials of the workspace into C.
__global__ void gemm_reduce_kernel(const float* __restrict__ W, float* __restrict__ C) {
    using namespace gk;
    const int e = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (e >= M * N) return;
    float4 s = *reinterpret_cast<const float4*>(W + e);
#pragma unroll
    for (int z = 1; z < SPLITK; ++z) {
        const float4 v = *reinterpret_cast<const float4*>(W + static_cast<std::size_t>(z) * (M * N) + e);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    *reinterpret_cast<float4*>(C + e) = s;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static float* ws = nullptr;
    if (!ws) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        cudaMalloc(&ws, sizeof(float) * WS_FLOATS);
    }
    const dim3 grid(N / BN, M / BM, SPLITK);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, ws);
    gemm_reduce_kernel<<<(M * N / 4 + 255) / 256, 256, 0, stream>>>(ws, C);
}
