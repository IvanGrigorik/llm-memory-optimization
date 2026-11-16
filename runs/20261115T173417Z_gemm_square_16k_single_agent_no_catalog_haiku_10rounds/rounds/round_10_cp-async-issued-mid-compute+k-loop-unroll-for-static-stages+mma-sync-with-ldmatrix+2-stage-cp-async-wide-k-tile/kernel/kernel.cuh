// FP16 GEMM on tensor cores: mma.sync m16n8k16 (FP32 accum), cp.async 2-stage pipeline with BK=64,
// ldmatrix (+trans for B), XOR-swizzled shared tiles, grouped block rasterization.
// Block tile 128x256x64, 8 warps (2x4), each warp 64x64. K loop unrolled by 2 for static stage
// indices. GROUP_M=16. B tile loads issued first. The next-stage cp.async copies are issued
// between the two k16 steps to spread LSU traffic.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace gemm_v10 {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 256, BK = 64;
constexpr int THREADS = 256;                   // 8 warps: 2 (M) x 4 (N), each 64x64
constexpr int STAGES = 2;
constexpr int GROUP_M = 16;
constexpr int A_BYTES = BM * BK * 2;           // 16 KB per stage
constexpr int B_BYTES = BK * BN * 2;           // 32 KB per stage
constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;  // 96 KB, 1 block/SM
constexpr int KT = K / BK;                     // 256 (even, required by the 2x unroll)
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be tile-divisible");
static_assert((M / BM) % GROUP_M == 0, "group must divide row blocks");
static_assert(KT % 2 == 0, "unroll by 2 needs an even K tile count");
}  // namespace gemm_v10

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int P>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(P) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// C[M,N] = A[M,K] * B[K,N], row-major, FP16 inputs, FP32 output.
__global__ void __launch_bounds__(gemm_v10::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                                 const __half* __restrict__ B,
                                                                 float* __restrict__ C) {
    using namespace gemm_v10;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    const uint32_t smem_base = smem_addr(smem_raw);

    const int pid = blockIdx.x;
    const int num_pid_n = N / BN;
    const int num_in_group = GROUP_M * num_pid_n;
    const int group = pid / num_in_group;
    const int pid_m = group * GROUP_M + (pid % GROUP_M);
    const int pid_n = (pid % num_in_group) / GROUP_M;
    const int bm = pid_m * BM, bn = pid_n * BN;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    // A tile [128][64]: 128B rows, 8 chunks, chunk ^= row&7
    // B tile [64][256]: 512B rows, 32 chunks, chunk ^= row&7
    auto load_stage = [&](int stage, int kt) {
        const int k0 = kt * BK;
        const uint32_t sA = smem_base + stage * STAGE_BYTES;
        const uint32_t sB = sA + A_BYTES;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = tid + j * THREADS;
            const int r = i >> 5, c = i & 31;
            const __half* src = B + (size_t)(k0 + r) * N + bn + c * 8;
            cp_async16(sB + r * 512 + ((c ^ (r & 7)) << 4), src);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = tid + j * THREADS;
            const int r = i >> 3, c = i & 7;
            const __half* src = A + (size_t)(bm + r) * K + k0 + c * 8;
            cp_async16(sA + r * 128 + ((c ^ (r & 7)) << 4), src);
        }
    };

    const int a_row = wm * 64 + (lane & 15);
    const int a_kc = lane >> 4;
    const int b_k = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int b_nc0 = wn * 8 + (lane >> 4);

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][nt][q] = 0.f;

    // one K tile: stage S is compile-time (0 or 1); the next tile goes into stage 1-S
    auto step = [&](int kt, auto S) {
        constexpr int s = decltype(S)::value;
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kt + 1;
        const uint32_t sbase = smem_base + s * STAGE_BYTES;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t af[4][4];
            uint32_t bf[8][2];
            const int kc = kk * 2 + a_kc;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                ldsm_x4(af[mi], sbase + a_row * 128 + mi * 2048 + ((kc ^ (lane & 7)) << 4));
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t r4[4];
                ldsm_x4_t(r4, sbase + A_BYTES + (kk * 16 + b_k) * 512 + (((b_nc0 + p * 2) ^ (lane & 7)) << 4));
                bf[2 * p][0] = r4[0];
                bf[2 * p][1] = r4[1];
                bf[2 * p + 1][0] = r4[2];
                bf[2 * p + 1][1] = r4[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) mma16816(acc[mi][nt], af[mi], bf[nt]);
            // stage 1-s was last read in the previous tile and is safe after the barrier above
            if (kk == 0 && nk < KT) load_stage(1 - s, nk);
        }
        cp_async_commit();
    };

    load_stage(0, 0);
    cp_async_commit();

    for (int kt = 0; kt < KT; kt += 2) {
        step(kt, std::integral_constant<int, 0>{});
        step(kt + 1, std::integral_constant<int, 1>{});
    }
    cp_async_wait<0>();

#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int row = bm + wm * 64 + mi * 16 + (lane >> 2);
            const int col = bn + wn * 64 + nt * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(C + (size_t)row * N + col) = make_float2(acc[mi][nt][0], acc[mi][nt][1]);
            *reinterpret_cast<float2*>(C + (size_t)(row + 8) * N + col) = make_float2(acc[mi][nt][2], acc[mi][nt][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_v10;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    const int grid = (M / BM) * (N / BN);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
