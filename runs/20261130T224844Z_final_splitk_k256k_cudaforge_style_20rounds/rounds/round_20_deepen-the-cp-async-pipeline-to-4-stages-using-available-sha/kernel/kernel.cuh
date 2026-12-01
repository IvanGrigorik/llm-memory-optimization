#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <stdint.h>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 1024;
constexpr int STAGES = 4;
constexpr int SPLIT_K = 16;
constexpr int TILES_PER_SPLIT = K / (SPLIT_K * BK); // 512
constexpr int A_STAGE_ELEMS = BM * BK; // 4096
constexpr int B_STAGE_ELEMS = BK * BN; // 8192
constexpr int SHARED_BYTES = STAGES * (A_STAGE_ELEMS + B_STAGE_ELEMS) * static_cast<int>(sizeof(__half));
constexpr int A_CHUNKS = BM * (BK / 8); // 512
constexpr int B_CHUNKS = BK * (BN / 8); // 1024
static_assert(K % (SPLIT_K * BK) == 0, "K must be divisible");
static_assert(M % BM == 0 && N % BN == 0, "M,N must be multiples");
static_assert(SHARED_BYTES <= 101376, "Shared memory exceeds opt-in limit");
static_assert(A_CHUNKS == 512, "A chunk count mismatch");
static_assert(B_CHUNKS == THREADS, "B chunk count mismatch");
static_assert(BK == 32, "BK assumed 32");
static_assert(STAGES == 4, "STAGES assumed 4");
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
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_STAGE_ELEMS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 3;   // 0..3
    const int warp_n = warp & 7;    // 0..7
    const int warp_row = warp_m * 32;
    const int warp_col = warp_n * 32;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int k_start = blockIdx.z * (K / SPLIT_K);

    auto load_stage = [&](int stage, int k0) {
        // A: 128 rows x 4 chunks = 512 chunks, one per thread for tid < 512
        if (tid < 512) {
            const int row = tid >> 2;       // 0..127
            const int chunk = tid & 3;      // 0..3
            const int col = chunk * 8;
            const __half* src = A + static_cast<size_t>(bm + row) * K + (k0 + col);
            const int sw_chunk = chunk ^ (row & 3);
            __half* dst = As + stage * A_STAGE_ELEMS + row * BK + sw_chunk * 8;
            cp_async_16(dst, src);
        }
        // B: 32 rows x 32 chunks = 1024 chunks, one per thread
        {
            const int row = tid >> 5;       // 0..31
            const int chunk = tid & 31;     // 0..31
            const int col = chunk * 8;
            const __half* src = B + static_cast<size_t>(k0 + row) * N + (bn + col);
            const int sw_chunk = chunk ^ (row & 31);
            __half* dst = Bs + stage * B_STAGE_ELEMS + row * BN + sw_chunk * 8;
            cp_async_16(dst, src);
        }
    };

    // Preload first 3 tiles into stages 0, 1, 2
    load_stage(0, k_start + 0);
    cp_async_commit();
    load_stage(1, k_start + BK);
    cp_async_commit();
    load_stage(2, k_start + 2 * BK);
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
        if (i < TILES_PER_SPLIT - 3) {
            cp_async_wait<2>();
            __syncthreads();
            const int next_tile = i + 3;
            const int next_stage = next_tile & 3;
            load_stage(next_stage, k_start + next_tile * BK);
            cp_async_commit();
        } else {
            if (i == TILES_PER_SPLIT - 3) {
                cp_async_wait<2>();
                __syncthreads();
            } else if (i == TILES_PER_SPLIT - 2) {
                cp_async_wait<1>();
                __syncthreads();
            } else { // i == TILES_PER_SPLIT - 1
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        const int stage = i & 3;
        __half* As_cur = As + stage * A_STAGE_ELEMS;
        __half* Bs_cur = Bs + stage * B_STAGE_ELEMS;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            uint32_t a0[4], a1[4];

            // A fragments m=0
            {
                int r = warp_row + (lane % 16);
                int c = k_sub + (lane / 16) * 8;
                int chunk = c >> 3;
                int sw_chunk = chunk ^ (r & 3);
                int phys_c = sw_chunk * 8 + (c & 7);
                __half* ptr = As_cur + r * BK + phys_c;
                unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3])
                    : "r"(saddr));
            }
            // A fragments m=1
            {
                int r = warp_row + 16 + (lane % 16);
                int c = k_sub + (lane / 16) * 8;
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
            for (int n_pair = 0; n_pair < 2; ++n_pair) {
                const int n0 = n_pair * 2;
                const int n1 = n0 + 1;
                const int col_base0 = warp_col + n0 * 8;
                const int r = k_sub + (lane & 15);
                const int c = col_base0 + ((lane >> 4) * 8);
                const int chunk = c >> 3;
                const int sw_chunk = chunk ^ (r & 31);
                const int phys_c = sw_chunk * 8; // + (c & 7) == 0
                __half* ptr = Bs_cur + r * BN + phys_c;
                unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                    : "r"(saddr));

                // n0
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0][n0][0]), "+f"(acc[0][n0][1]), "+f"(acc[0][n0][2]), "+f"(acc[0][n0][3])
                    : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]),
                      "r"(b[0]), "r"(b[1])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[1][n0][0]), "+f"(acc[1][n0][1]), "+f"(acc[1][n0][2]), "+f"(acc[1][n0][3])
                    : "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
                      "r"(b[0]), "r"(b[1])
                );

                // n1
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[0][n1][0]), "+f"(acc[0][n1][1]), "+f"(acc[0][n1][2]), "+f"(acc[0][n1][3])
                    : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]),
                      "r"(b[2]), "r"(b[3])
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[1][n1][0]), "+f"(acc[1][n1][1]), "+f"(acc[1][n1][2]), "+f"(acc[1][n1][3])
                    : "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
                      "r"(b[2]), "r"(b[3])
                );
            }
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
            atomicAdd(&C[static_cast<size_t>(row0) * N + col0], acc[m][n][0]);
            atomicAdd(&C[static_cast<size_t>(row0) * N + col1], acc[m][n][1]);
            atomicAdd(&C[static_cast<size_t>(row1) * N + col0], acc[m][n][2]);
            atomicAdd(&C[static_cast<size_t>(row1) * N + col1], acc[m][n][3]);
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
