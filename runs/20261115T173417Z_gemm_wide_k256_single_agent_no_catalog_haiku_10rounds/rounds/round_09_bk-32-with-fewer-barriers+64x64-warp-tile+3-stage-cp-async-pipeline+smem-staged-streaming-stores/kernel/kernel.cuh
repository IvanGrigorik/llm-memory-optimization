// FP16 x FP16 -> FP32 GEMM, 32768x32768x256, mma.sync m16n8k16.
// 128x256 block tile, 8 warps (64x64 each), BK=32 with a 3-stage cp.async pipeline
// in dynamic smem (half the k-tile barriers), smem-staged 16-byte streaming stores.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 256, BK = 32, THREADS = 256, STAGES = 3;
constexpr int KT = K / BK;
constexpr int A_LD = BK + 8;         // 40 halves (80 B stride), conflict-free ldmatrix
constexpr int B_LD = BN + 8;         // 264 halves (528 B stride), conflict-free ldmatrix
constexpr int A_STAGE = BM * A_LD;
constexpr int B_STAGE = BK * B_LD;
constexpr int STAGE_HALVES = A_STAGE + B_STAGE;
constexpr int SMEM_BYTES = STAGES * STAGE_HALVES * 2;   // 81408
constexpr int A_CHUNKS = BM * BK / 8;   // 512 x 16B
constexpr int B_CHUNKS = BK * BN / 8;   // 1024 x 16B
constexpr int CS_LD = 36;               // padded fp32 row stride for staging
constexpr int CS_WARP = 16 * CS_LD;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile evenly");
static_assert(THREADS / 32 * CS_WARP * 4 <= SMEM_BYTES, "staging must fit in pipeline smem");
static_assert(SMEM_BYTES <= 99 * 1024, "dynamic smem limit");
}  // namespace gemm_baseline

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Block tile 128x256; 8 warps in a 2x4 layout, each warp 64x64.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 1) gemm_kernel(const __half* __restrict__ A,
                                                                         const __half* __restrict__ B,
                                                                         float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ __align__(128) __half smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    auto As_of = [&](int s) { return smem + s * STAGE_HALVES; };
    auto Bs_of = [&](int s) { return smem + s * STAGE_HALVES + A_STAGE; };

    auto load_stage = [&](int buf, int k0) {
        __half* as = As_of(buf);
        __half* bs = Bs_of(buf);
#pragma unroll
        for (int q = tid; q < A_CHUNKS; q += THREADS) {
            const int r = q / (BK / 8), c = (q % (BK / 8)) * 8;
            cp_async16(smem_u32(as + r * A_LD + c), A + (size_t)(bm + r) * K + k0 + c);
        }
#pragma unroll
        for (int q = tid; q < B_CHUNKS; q += THREADS) {
            const int r = q / (BN / 8), c = (q % (BN / 8)) * 8;
            cp_async16(smem_u32(bs + r * B_LD + c), B + (size_t)(k0 + r) * N + bn + c);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s * BK);
        cp_async_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < KT) load_stage((kt + STAGES - 1) % STAGES, (kt + STAGES - 1) * BK);
        cp_async_commit();

        const int cur = kt % STAGES;
        const __half* as = As_of(cur);
        const __half* bs = Bs_of(cur);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[4][4];
            uint32_t bf[8][2];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldmatrix_x4(af[i], smem_u32(as + (wm * 64 + i * 16 + (lane & 15)) * A_LD + kk + (lane >> 4) * 8));
#pragma unroll
            for (int jp = 0; jp < 4; ++jp)
                ldmatrix_x4_trans(bf[2 * jp][0], bf[2 * jp][1], bf[2 * jp + 1][0], bf[2 * jp + 1][1],
                                  smem_u32(bs + (kk + (lane & 15)) * B_LD + wn * 64 + jp * 16 + (lane >> 4) * 8));
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) mma16816(acc[i][j], af[i], bf[j][0], bf[j][1]);
        }
    }
    __syncthreads();

    // Epilogue: per-warp 16x32 fp32 slabs staged in pipeline smem, then 16-byte streaming stores.
    float* cs_base = reinterpret_cast<float*>(smem) + warp * CS_WARP;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = lane >> 2, cc = j * 8 + (lane & 3) * 2;
                *reinterpret_cast<float2*>(cs_base + rr * CS_LD + cc) =
                    make_float2(acc[i][h * 4 + j][0], acc[i][h * 4 + j][1]);
                *reinterpret_cast<float2*>(cs_base + (rr + 8) * CS_LD + cc) =
                    make_float2(acc[i][h * 4 + j][2], acc[i][h * 4 + j][3]);
            }
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int idx = t * 32 + lane;
                const int rr = idx >> 3, c4 = (idx & 7) * 4;
                const float4 v = *reinterpret_cast<const float4*>(cs_base + rr * CS_LD + c4);
                const int r = bm + wm * 64 + i * 16 + rr, c = bn + wn * 64 + h * 32 + c4;
                __stcs(reinterpret_cast<float4*>(C + (size_t)r * N + c), v);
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
