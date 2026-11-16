// FP16 x FP16 -> FP32 GEMM for M=32768, N=32768, K=256 on tensor cores (WMMA).
// 128x256 block tile, 8 warps (warp tile 64x64, 2x4 warps), K loop in chunks of 32
// with a 3-stage cp.async pipeline (dynamic smem ~81 KB, loads issued two chunks
// ahead). Epilogue stages 16x32 strips through padded smem and writes float4 row segments.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 256, BK = 32, THREADS = 256, NSTAGE = 3;
constexpr int A_ELEMS = BM * (BK + 8);           // 128 x 40 halves
constexpr int B_ELEMS = BK * (BN + 8);           // 32 x 264 halves
constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;   // per stage
constexpr int SMEM_BYTES = NSTAGE * STAGE_ELEMS * 2;  // 81408 B (also covers epilogue scratch)
constexpr int SCR_LD = 36;                       // padded fp32 scratch row stride
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
static_assert(8 * 16 * SCR_LD * 4 <= SMEM_BYTES, "epilogue scratch must fit");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_PENDING)); }

__global__ void __launch_bounds__(256, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    constexpr int NK = K / BK;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* sh = reinterpret_cast<__half*>(smem_raw);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warps: 64 x 64 per warp
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    auto load_stage = [&](int buf, int k0) {
        __half* As_ = sh + buf * STAGE_ELEMS;
        __half* Bs_ = As_ + A_ELEMS;
#pragma unroll
        for (int q = 0; q < 2; ++q) {  // 512 16-B chunks of A tile
            const int idx = tid + q * THREADS;
            const int r = idx >> 2, c = (idx & 3) * 8;
            cp_async16(As_ + r * (BK + 8) + c, A + static_cast<std::size_t>(bm + r) * K + k0 + c);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {  // 1024 16-B chunks of B tile
            const int idx = tid + q * THREADS;
            const int r = idx >> 5, c = (idx & 31) * 8;
            cp_async16(Bs_ + r * (BN + 8) + c, B + static_cast<std::size_t>(k0 + r) * N + bn + c);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    load_stage(0, 0);
    cp_async_commit();
    load_stage(1, BK);
    cp_async_commit();

    for (int kt = 0; kt < NK; ++kt) {
        if (kt + 2 < NK) load_stage((kt + 2) % NSTAGE, (kt + 2) * BK);
        cp_async_commit();
        cp_async_wait<2>();
        __syncthreads();

        const __half* As_ = sh + (kt % NSTAGE) * STAGE_ELEMS;
        const __half* Bs_ = As_ + A_ELEMS;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                wmma::load_matrix_sync(a[i], As_ + (wm * 64 + i * 16) * (BK + 8) + kk * 16, BK + 8);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                wmma::load_matrix_sync(b[j], Bs_ + kk * 16 * (BN + 8) + wn * 64 + j * 16, BN + 8);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    __syncthreads();

    // Epilogue: per warp a 16 x 36 fp32 scratch; each (row-strip, 32-col half) goes out as float4.
    float* scratch = reinterpret_cast<float*>(smem_raw) + warp * (16 * SCR_LD);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wmma::store_matrix_sync(scratch, acc[i][2 * h], SCR_LD, wmma::mem_row_major);
            wmma::store_matrix_sync(scratch + 16, acc[i][2 * h + 1], SCR_LD, wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = p * 32 + lane;
                const int row = idx >> 3, c4 = idx & 7;
                const float4 v = *reinterpret_cast<const float4*>(scratch + row * SCR_LD + c4 * 4);
                const std::size_t grow = static_cast<std::size_t>(bm + wm * 64 + i * 16 + row);
                *reinterpret_cast<float4*>(C + grow * N + bn + wn * 64 + h * 32 + c4 * 4) = v;
            }
            __syncwarp();
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN, M / BM);
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
