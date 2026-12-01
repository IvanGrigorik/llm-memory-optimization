#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 256, BN = 128, BK = 16;
constexpr int THREADS = 1024;
constexpr int STAGES = 5;
constexpr int A_LD = 24;
constexpr int B_LD = 24;
constexpr int B_TILE_STRIDE = 16 * B_LD;  // 384 half
constexpr int SPLIT_K = 8;
constexpr int TILES_PER_SPLIT = K / (SPLIT_K * BK); // 2048
constexpr int A_STAGE_ELEMS = BM * A_LD; // 6144
constexpr int KT = BK / 16; // 1
constexpr int NT = BN / 16; // 8
constexpr int CHUNKS_PER_TILE = 16 * (16 / 8); // 32
constexpr int B_STAGE_ELEMS = KT * NT * B_TILE_STRIDE; // 3072
constexpr int SHARED_BYTES = STAGES * (A_STAGE_ELEMS + B_STAGE_ELEMS) * static_cast<int>(sizeof(__half));
constexpr int A_CHUNKS = BM * (BK / 8); // 512
constexpr int B_CHUNKS = KT * NT * CHUNKS_PER_TILE; // 256
static_assert(K % (SPLIT_K * BK) == 0, "K must be divisible");
static_assert(M % BM == 0 && N % BN == 0, "M,N must be multiples");
static_assert(A_CHUNKS <= THREADS, "A chunks must fit threads");
static_assert(B_CHUNKS <= THREADS, "B chunks must fit threads");
static_assert(A_CHUNKS + B_CHUNKS <= THREADS, "A+B chunks must fit threads");
static_assert(SHARED_BYTES <= 101376, "Shared memory exceeds opt-in limit");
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

__global__ void __launch_bounds__(1024, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace gemm_baseline;
    using namespace nvcuda;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_STAGE_ELEMS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 2;   // warp / 4, 0..7
    const int warp_n = warp & 3;    // warp % 4, 0..3
    const int warp_row = warp_m * 32;
    const int warp_col = warp_n * 32;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int k_start = blockIdx.z * (K / SPLIT_K);

    auto load_stage = [&](int stage, int k0) {
        const int idx = tid;
        if (idx < A_CHUNKS) {
            // A load: BM * (BK / 8) = 512 chunks, one per thread for first 512 threads.
            const int row = idx >> 1;       // idx / (BK/8), BK/8 = 2
            const int col_chunk = idx & 1;  // idx % 2
            const int col = col_chunk * 8;
            const __half* src = A + static_cast<std::size_t>(bm + row) * K + (k0 + col);
            __half* dst = As + stage * A_STAGE_ELEMS + row * A_LD + col;
            cp_async_16(dst, src);
        } else if (idx < A_CHUNKS + B_CHUNKS) {
            // B load: KT * NT * CHUNKS_PER_TILE = 256 chunks.
            const int b_idx = idx - A_CHUNKS;
            const int tile_idx = b_idx / CHUNKS_PER_TILE; // 0..7
            const int within = b_idx % CHUNKS_PER_TILE;
            const int row = within >> 1;       // within / 2
            const int chunk = within & 1;      // within % 2
            const int c = chunk * 8;
            const int global_row = k0 + row;
            const int global_col = bn + tile_idx * 16 + c;
            const __half* src = B + static_cast<std::size_t>(global_row) * N + global_col;
            __half* dst = Bs + stage * B_STAGE_ELEMS + tile_idx * B_TILE_STRIDE + row * B_LD + c;
            cp_async_16(dst, src);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int ii = 0; ii < 2; ++ii)
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) wmma::fill_fragment(acc[ii][jj], 0.0f);

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, k_start + s * BK);
        cp_async_commit();
    }

    for (int i = 0; i < TILES_PER_SPLIT; ++i) {
        if (i < TILES_PER_SPLIT - 3) {
            cp_async_wait<3>();
        } else if (i == TILES_PER_SPLIT - 3) {
            cp_async_wait<2>();
        } else if (i == TILES_PER_SPLIT - 2) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int cur_stage = i % STAGES;
        __half* As_cur = As + cur_stage * A_STAGE_ELEMS;
        __half* Bs_cur = Bs + cur_stage * B_STAGE_ELEMS;

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
        #pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            wmma::load_matrix_sync(a[ii], As_cur + (warp_row + ii * 16) * A_LD, A_LD);
        }

        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
            const int nt = warp_n * 2 + jj;
            const int tile_idx = nt; // KT == 1
            __half* tile_ptr = Bs_cur + tile_idx * B_TILE_STRIDE;
            wmma::load_matrix_sync(b, tile_ptr, B_LD);
            #pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                wmma::mma_sync(acc[ii][jj], a[ii], b, acc[ii][jj]);
            }
        }

        const int next_tile = i + STAGES - 1;
        if (next_tile < TILES_PER_SPLIT) {
            const int next_stage = next_tile % STAGES;
            const int next_k0 = k_start + next_tile * BK;
            load_stage(next_stage, next_k0);
            cp_async_commit();
        }
    }

    __syncthreads();
    float* Cs = reinterpret_cast<float*>(smem_raw);
    #pragma unroll
    for (int ii = 0; ii < 2; ++ii) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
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
