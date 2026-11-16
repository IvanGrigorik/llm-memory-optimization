// FP16 x FP16 -> FP32 GEMM on tensor cores (WMMA) for the fixed shape M=32768, N=32768, K=256.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_tuned {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 128, BK = 32, THREADS = 256;  // 8 warps, each 64x32 of C
constexpr int NK = K / BK;                                  // 8 K-tiles
constexpr int ASTR = BK + 8;                                // padded A row stride (halves)
constexpr int BSTR = BN + 8;                                // padded B row stride (halves)
constexpr int CSTR = 36;                                    // padded fp32 epilogue row stride
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
}  // namespace gemm_tuned

// Shared memory: the operand stages (2 x (128x40 A + 32x136 B) halves, 37.9 KB) are
// reused as the fp32 epilogue staging buffer after the main loop.
union SmemT {
    struct {
        __half As[2][gemm_tuned::BM][gemm_tuned::ASTR];
        __half Bs[2][gemm_tuned::BK][gemm_tuned::BSTR];
    } in;
    float Cw[8][16][gemm_tuned::CSTR];
};
__shared__ __align__(128) SmemT sm;

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NW>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NW)); }

// Asynchronously copy one K-tile of A (128x32) and B (32x128) into stage `buf`, 16 B per op.
__device__ __forceinline__ void load_stage(int kt, int buf, const __half* __restrict__ A,
                                           const __half* __restrict__ B, int bm, int bn, int tid) {
    using namespace gemm_tuned;
    const int k0 = kt * BK;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 2, c = e & 3;
        cp_async16(&sm.in.As[buf][r][c * 8], A + static_cast<std::size_t>(bm + r) * K + k0 + c * 8);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 4, c = e & 15;
        cp_async16(&sm.in.Bs[buf][r][c * 8], B + static_cast<std::size_t>(k0 + r) * N + bn + c * 8);
    }
}

// C[M,N] = A[M,K] * B[K,N], row-major. Each block computes a 128x128 tile of C.
// Two-stage cp.async pipeline over K (prefetch the next tile while computing the current one),
// padded shared-memory rows to avoid bank conflicts, and a shared-memory epilogue that writes
// full 128-byte row segments with float4 stores.
__global__ void __launch_bounds__(gemm_tuned::THREADS, 2) gemm_kernel(const __half* __restrict__ A,
                                                                       const __half* __restrict__ B,
                                                                       float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_tuned;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warp grid, warp tile 64x32
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    load_stage(0, 0, A, B, bm, bn, tid);
    cp_async_commit();

    for (int kt = 0; kt < NK; ++kt) {
        cp_async_wait<0>();
        __syncthreads();  // stage kt landed; everyone finished computing stage kt-1
        if (kt + 1 < NK) load_stage(kt + 1, (kt + 1) & 1, A, B, bm, bn, tid);
        cp_async_commit();

        const int buf = kt & 1;
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                wmma::load_matrix_sync(a[i], &sm.in.As[buf][wm * 64 + i * 16][ks], ASTR);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(b[j], &sm.in.Bs[buf][ks][wn * 32 + j * 16], BSTR);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    cp_async_wait<0>();
    __syncthreads();  // all operand reads done; smem can be reused for the epilogue

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&sm.Cw[warp][0][j * 16], acc[i][j], CSTR, wmma::mem_row_major);
        __syncwarp();
        // 16 rows x 32 floats = 128 float4; each lane stores 4 of them, rows fully coalesced.
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int e = lane + 32 * t;
            const int r = e >> 3, cv = e & 7;
            const float4 v = *reinterpret_cast<const float4*>(&sm.Cw[warp][r][cv * 4]);
            const int row = bm + wm * 64 + i * 16 + r;
            const int col = bn + wn * 32 + cv * 4;
            *reinterpret_cast<float4*>(C + static_cast<std::size_t>(row) * N + col) = v;
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_tuned;
    const dim3 grid(N / BN, M / BM);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
