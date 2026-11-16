// FP16 x FP16 -> FP32 GEMM for M=32, N=28672, K=8192.
// mma.sync m16n8k16 tensor cores; cp.async 16B loads into a 4-stage smem pipeline.
// 128-column tiles (256B contiguous B row segments), BK=32, 8 warps, 2 blocks/SM.
// B loads carry an L2::256B prefetch hint to improve DRAM burst efficiency.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 32, N = 28672, K = 8192;
constexpr int BN = 128, BK = 32, THREADS = 256, STAGES = 4;
constexpr int LDA = BK + 8;   // A smem row stride (halves): 80B -> conflict-free ldmatrix
constexpr int LDB = BN + 8;   // B smem row stride (halves): 272B -> conflict-free ldmatrix
constexpr int KT = K / BK;
constexpr int A_STAGE = M * LDA, B_STAGE = BK * LDB;
constexpr size_t SMEM_BYTES = (size_t)STAGES * (A_STAGE + B_STAGE) * sizeof(__half);
static_assert(N % BN == 0 && K % BK == 0 && M == 32, "shape");
}  // namespace gemm_baseline

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(g));
}
__device__ __forceinline__ void cp_async16_pf256(uint32_t saddr, const void* g) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(saddr), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N_PENDING));
}

__global__ void __launch_bounds__(gemm_baseline::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);   // [STAGES][M][LDA]
    __half* Bs = As + STAGES * A_STAGE;                  // [STAGES][BK][LDB]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bn = blockIdx.x * BN;
    const int g = lane >> 2, t = lane & 3;

    auto load_stage = [&](int kt, int s) {
        const int k0 = kt * BK;
        __half* as = As + s * A_STAGE;
        __half* bs = Bs + s * B_STAGE;
        if (tid < M * (BK / 8)) {  // A: 32 rows x 4 chunks = 128 chunks
            const int r = tid >> 2, cc = tid & 3;
            cp_async16(smem_u32(as + r * LDA + cc * 8), A + r * K + k0 + cc * 8);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {  // B: 32 rows x 16 chunks = 512 chunks
            const int c = tid + i * THREADS, r = c >> 4, cc = c & 15;
            cp_async16_pf256(smem_u32(bs + r * LDB + cc * 8), B + (size_t)(k0 + r) * N + bn + cc * 8);
        }
    };

    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(s, s);
        cp_async_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kt + STAGES - 1;
        if (nk < KT) load_stage(nk, nk % STAGES);
        cp_async_commit();

        const int s = kt % STAGES;
        const __half* as = As + s * A_STAGE;
        const __half* bs = Bs + s * B_STAGE;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[2][4], bf[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const __half* p = as + (mi * 16 + (lane & 15)) * LDA + kk + (lane >> 4) * 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af[mi][0]), "=r"(af[mi][1]), "=r"(af[mi][2]), "=r"(af[mi][3])
                             : "r"(smem_u32(p)));
            }
            {
                const int idx = lane >> 3;
                const __half* p = bs + (kk + (lane & 7) + (idx & 1) * 8) * LDB + warp * 16 + (idx >> 1) * 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3])
                             : "r"(smem_u32(p)));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][nt][0]), "+f"(acc[mi][nt][1]), "+f"(acc[mi][nt][2]), "+f"(acc[mi][nt][3])
                        : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]), "r"(bf[nt * 2]),
                          "r"(bf[nt * 2 + 1]));
                }
        }
    }

    // Epilogue: fragments straight to global as float2 pairs.
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = bn + warp * 16 + nt * 8 + 2 * t;
            const int r0 = mi * 16 + g, r1 = r0 + 8;
            *reinterpret_cast<float2*>(C + (size_t)r0 * N + col) = make_float2(acc[mi][nt][0], acc[mi][nt][1]);
            *reinterpret_cast<float2*>(C + (size_t)r1 * N + col) = make_float2(acc[mi][nt][2], acc[mi][nt][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
        attr_set = true;
    }
    const dim3 grid(N / BN, 1);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
