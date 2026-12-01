#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;
constexpr int STAGES = 3;
constexpr int BN_PAD = 132;
constexpr int SPLIT_K = 4;
constexpr int TILES_PER_SPLIT = K / (SPLIT_K * BK);
constexpr int SHARED_BYTES = STAGES * (BM * BK + BK * BN_PAD) * sizeof(__half);
static_assert(K % (SPLIT_K * BK) == 0, "K must be divisible");
static_assert(M % BM == 0 && N % BN == 0, "M,N must be multiples");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__global__ void __launch_bounds__(256, 2) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace gemm_baseline;
    using namespace nvcuda;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half (*As)[BM][BK] = reinterpret_cast<__half (*)[BM][BK]>(smem_raw);
    __half* Bs = reinterpret_cast<__half*>(smem_raw + STAGES * BM * BK * sizeof(__half));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / 2;
    const int warp_n = warp % 2;
    const int warp_row = warp_m * 32;
    const int warp_col = warp_n * 64;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int k_start = blockIdx.z * (K / SPLIT_K);

    constexpr int NT = BN / 16;  // 8
    constexpr int KT = BK / 16;  // 2
    constexpr int TILE_STRIDE = 16 * 16 + 8;  // 264 half
    constexpr int CHUNKS_PER_TILE = 16 * (16 / 8);  // 32
    constexpr int TOTAL_CHUNKS = KT * NT * CHUNKS_PER_TILE;  // 512

    auto load_stage = [&](int stage, int k0) {
        // A tile: BM x BK
        for (int idx = tid; idx < BM * (BK / 8); idx += THREADS) {
            const int row = idx / (BK / 8);
            const int col_chunk = idx % (BK / 8);
            const int col = col_chunk * 8;
            const __half* src = A + static_cast<std::size_t>(bm + row) * K + (k0 + col);
            __half* dst = &As[stage][row][col];
            cp_async_16(dst, src);
        }
        // B tile: BK x BN in tiled layout
        __half* Bs_stage = Bs + stage * (BK * BN_PAD);
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
            const int tile_idx = idx / CHUNKS_PER_TILE;
            const int within = idx % CHUNKS_PER_TILE;
            const int row = within / 2;
            const int chunk = within % 2;
            const int c = chunk * 8;
            const int kt = tile_idx / NT;
            const int nt = tile_idx % NT;
            const int global_row = k0 + kt * 16 + row;
            const int global_col = bn + nt * 16 + c;
            const __half* src = B + static_cast<std::size_t>(global_row) * N + global_col;
            __half* dst = Bs_stage + tile_idx * TILE_STRIDE + row * 16 + c;
            cp_async_16(dst, src);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
    for (int ii = 0; ii < 2; ++ii)
        for (int jj = 0; jj < 4; ++jj) wmma::fill_fragment(acc[ii][jj], 0.0f);

    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, k_start + s * BK);
        cp_async_commit();
    }

    for (int i = 0; i < TILES_PER_SPLIT; ++i) {
        const bool has_next = (i + STAGES - 1 < TILES_PER_SPLIT);
        if (has_next) {
            cp_async_wait<STAGES - 2>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int cur_stage = i % STAGES;
        __half* Bs_cur = Bs + cur_stage * (BK * BN_PAD);
        for (int kk = 0; kk < 2; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            for (int ii = 0; ii < 2; ++ii) {
                wmma::load_matrix_sync(a[ii], &As[cur_stage][warp_row + ii * 16][kk * 16], BK);
            }
            for (int jj = 0; jj < 4; ++jj) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                const int nt = warp_n * 4 + jj;
                const int tile_idx = kk * NT + nt;
                __half* tile_ptr = Bs_cur + tile_idx * TILE_STRIDE;
                wmma::load_matrix_sync(b, tile_ptr, 16);
                for (int ii = 0; ii < 2; ++ii) {
                    wmma::mma_sync(acc[ii][jj], a[ii], b, acc[ii][jj]);
                }
            }
        }
        __syncthreads();

        if (has_next) {
            const int next_stage = (i + STAGES - 1) % STAGES;
            const int next_k0 = k_start + (i + STAGES - 1) * BK;
            load_stage(next_stage, next_k0);
            cp_async_commit();
        }
    }

    __syncthreads();
    float* Cs = reinterpret_cast<float*>(smem_raw);
    for (int ii = 0; ii < 2; ++ii) {
        for (int jj = 0; jj < 4; ++jj) {
            wmma::store_matrix_sync(Cs + warp * 256, acc[ii][jj], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int r = bm + warp_row + ii * 16 + (e >> 4);
                const int c = bn + warp_col + jj * 16 + (e & 15);
                atomicAdd(&C[static_cast<std::size_t>(r) * N + c], Cs[warp * 256 + e]);
            }
            __syncwarp();
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute((void*)gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES);
        configured = true;
    }
    cudaMemsetAsync(C, 0, M * N * sizeof(float), stream);
    const dim3 grid(N / BN, M / BM, SPLIT_K);
    gemm_kernel<<<grid, THREADS, SHARED_BYTES, stream>>>(A, B, C);
}
