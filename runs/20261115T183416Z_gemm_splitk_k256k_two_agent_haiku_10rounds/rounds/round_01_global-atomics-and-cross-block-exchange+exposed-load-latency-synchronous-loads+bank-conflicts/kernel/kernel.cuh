#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 32, THREADS = 256;
constexpr int SPLIT = 16;                 // split-K factor
constexpr int KS = K / SPLIT;             // K elements per split
constexpr int NK = KS / BK;               // k-chunks per block
constexpr int APAD = BK + 8, BPAD = BN + 8;  // padded rows: 80 B and 272 B (conflict relief, 16 B aligned)
constexpr int TILES = (M / BM) * (N / BN);
constexpr int TILE_ELEMS = BM * BN;
static_assert(KS % BK == 0 && M % BM == 0 && N % BN == 0, "shape");
}  // namespace gemm_cfg

// Per-split partial tiles and per-tile arrival counters (the counter resets itself).
__device__ float g_ws[(size_t)gemm_cfg::SPLIT * gemm_cfg::TILES * gemm_cfg::TILE_ELEMS];
__device__ unsigned int g_cnt[gemm_cfg::TILES];

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// C = A*B. Split-K over blockIdx.z; 2-stage cp.async pipeline; WMMA FP16->FP32.
// Each split writes its 128x128 partial tile; the last-arriving split block reduces
// the partials in fixed order and writes C (deterministic, no atomics on floats).
__global__ void __launch_bounds__(gemm_cfg::THREADS, 2) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                                   float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_cfg;
    __shared__ __align__(128) __half As[2][BM][APAD];
    __shared__ __align__(128) __half Bs[2][BK][BPAD];
    __shared__ int s_last;

    const int tid = threadIdx.x, warp = tid / 32;
    const int wm = warp / 4, wn = warp % 4;  // 2x4 warps, each 64x32 of the tile
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const int split = blockIdx.z;
    const int tile = blockIdx.y * (N / BN) + blockIdx.x;
    const int kbase = split * KS;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto load_stage = [&](int buf, int k0) {
        #pragma unroll
        for (int e = tid; e < BM * (BK / 8); e += THREADS) {
            const int r = e / (BK / 8), c = (e % (BK / 8)) * 8;
            cp_async16(&As[buf][r][c], A + static_cast<std::size_t>(bm + r) * K + k0 + c);
        }
        #pragma unroll
        for (int e = tid; e < BK * (BN / 8); e += THREADS) {
            const int r = e / (BN / 8), c = (e % (BN / 8)) * 8;
            cp_async16(&Bs[buf][r][c], B + static_cast<std::size_t>(k0 + r) * N + bn + c);
        }
    };

    load_stage(0, kbase);
    cp_commit();
    for (int kt = 0; kt < NK; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < NK) load_stage(buf ^ 1, kbase + (kt + 1) * BK);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(a[i], &As[buf][wm * 64 + i * 16][ks], APAD);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[buf][ks][wn * 32 + j * 16], BPAD);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    // Write this split's partial tile (tile-local row-major, ldm = BN).
    float* ws_tile = g_ws + ((size_t)split * TILES + tile) * TILE_ELEMS;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(ws_tile + (wm * 64 + i * 16) * BN + wn * 32 + j * 16, acc[i][j], BN, wmma::mem_row_major);

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_cnt[tile], 1u);
        s_last = (prev == SPLIT - 1);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // Last arriver: reduce all split partials for this tile and write C.
    for (int q = tid; q < TILE_ELEMS / 4; q += THREADS) {
        float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int s = 0; s < SPLIT; ++s) {
            const float4 v = __ldcg(reinterpret_cast<const float4*>(
                g_ws + ((size_t)s * TILES + tile) * TILE_ELEMS + q * 4));
            s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
        }
        const int r = q / (BN / 4), c4 = q % (BN / 4);
        *reinterpret_cast<float4*>(C + static_cast<std::size_t>(bm + r) * N + bn + c4 * 4) = s4;
    }
    if (tid == 0) g_cnt[tile] = 0u;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
