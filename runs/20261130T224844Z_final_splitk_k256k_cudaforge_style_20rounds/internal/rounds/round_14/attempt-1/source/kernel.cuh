#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <stdint.h>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 512;
constexpr int STAGES = 2;
constexpr int SPLIT_K = 16;
constexpr int TILES_PER_SPLIT = K / (SPLIT_K * BK); // 512
constexpr int A_STAGE_ELEMS = BM * BK; // 4096
constexpr int B_STAGE_ELEMS = BK * BN; // 4096
constexpr int SHARED_BYTES = STAGES * (A_STAGE_ELEMS + B_STAGE_ELEMS) * static_cast<int>(sizeof(__half));
constexpr int A_CHUNKS = BM * (BK / 8); // 512
constexpr int B_CHUNKS = BK * (BN / 8); // 512
constexpr int TOTAL_CHUNKS = A_CHUNKS + B_CHUNKS; // 1024
static_assert(K % (SPLIT_K * BK) == 0, "K must be divisible");
static_assert(M % BM == 0 && N % BN == 0, "M,N must be multiples");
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

__global__ void __launch_bounds__(512, 3) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_STAGE_ELEMS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 2;   // 0..3
    const int warp_n = warp & 3;    // 0..3
    const int warp_row = warp_m * 32;
    const int warp_col = warp_n * 32;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int k_start = blockIdx.z * (K / SPLIT_K);

    auto load_stage = [&](int stage, int k0) {
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += THREADS) {
            if (idx < A_CHUNKS) {
                const int row = idx >> 2;       // idx / 4
                const int chunk = idx & 3;      // idx % 4
                const int col = chunk * 8;
                const __half* src = A + static_cast<std::size_t>(bm + row) * K + (k0 + col);
                const int sw_chunk = chunk ^ (row & 3);
                __half* dst = As + stage * A_STAGE_ELEMS + row * BK + sw_chunk * 8;
                cp_async_16(dst, src);
            } else {
                const int b_idx = idx - A_CHUNKS;
                const int row = b_idx >> 4;     // b_idx / 16
                const int chunk = b_idx & 15;   // b_idx % 16
                const int col = chunk * 8;
                const __half* src = B + static_cast<std::size_t>(k0 + row) * N + (bn + col);
                const int sw_chunk = chunk ^ (row & 15);
                __half* dst = Bs + stage * B_STAGE_ELEMS + row * BN + sw_chunk * 8;
                cp_async_16(dst, src);
            }
        }
    };

    load_stage(0, k_start + 0 * BK);
    cp_async_commit();
    load_stage(1, k_start + 1 * BK);
    cp_async_commit();

    float acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[m][n][e] = 0.0f;

    for (int i = 0; i < TILES_PER_SPLIT; ++i) {
        if (i < TILES_PER_SPLIT - 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int stage = i % STAGES;
        __half* As_cur = As + stage * A_STAGE_ELEMS;
        __half* Bs_cur = Bs + stage * B_STAGE_ELEMS;

        #pragma unroll
        for (int k_inner = 0; k_inner < 2; ++k_inner) {
            const int k_off = k_inner * 16;

            uint32_t a0[4], a1[4];
            // Load A fragments
            {
                // m = 0
                int r = warp_row + (lane % 16);
                int c = k_off + ((lane / 16) * 8);
                int chunk = c >> 3;
                int sw_chunk = chunk ^ (r & 3);
                int phys_c = sw_chunk * 8 + (c & 7);
                __half* ptr = As_cur + r * BK + phys_c;
                unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3])
                    : "r"(saddr));
            }
            {
                // m = 1
                int r = warp_row + 16 + (lane % 16);
                int c = k_off + ((lane / 16) * 8);
                int chunk = c >> 3;
                int sw_chunk = chunk ^ (r & 3);
                int phys_c = sw_chunk * 8 + (c & 7);
                __half* ptr = As_cur + r * BK + phys_c;
                unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3])
                    : "r"(saddr));
            }

            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int col_base = warp_col + n * 8;
                int r = k_off + (lane % 16);
                int c = col_base;
                int chunk = c >> 3;
                int sw_chunk = chunk ^ (r & 15);
                int phys_c = sw_chunk * 8 + (c & 7);
                __half* ptr = Bs_cur + r * BN + phys_c;
                unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                uint32_t b[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b[0]), "=r"(b[1])
                    : "r"(saddr));

                // mma m=0
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0][n][0]), "+f"(acc[0][n][1]), "+f"(acc[0][n][2]), "+f"(acc[0][n][3])
                    : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]),
                      "r"(b[0]), "r"(b[1])
                );
                // mma m=1
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[1][n][0]), "+f"(acc[1][n][1]), "+f"(acc[1][n][2]), "+f"(acc[1][n][3])
                    : "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
                      "r"(b[0]), "r"(b[1])
                );
            }
        }

        __syncthreads();

        const int next_tile = i + 2;
        if (next_tile < TILES_PER_SPLIT) {
            const int next_stage = i % STAGES;
            const int next_k0 = k_start + next_tile * BK;
            load_stage(next_stage, next_k0);
            cp_async_commit();
        }
    }

    const int group = lane >> 2;
    const int tig = lane & 3;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int row0 = bm + warp_row + m * 16 + group;
            int row1 = row0 + 8;
            int col0 = bn + warp_col + n * 8 + tig * 2;
            int col1 = col0 + 1;
            atomicAdd(&C[static_cast<std::size_t>(row0) * N + col0], acc[m][n][0]);
            atomicAdd(&C[static_cast<std::size_t>(row0) * N + col1], acc[m][n][1]);
            atomicAdd(&C[static_cast<std::size_t>(row1) * N + col0], acc[m][n][2]);
            atomicAdd(&C[static_cast<std::size_t>(row1) * N + col1], acc[m][n][3]);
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
