// FP16xFP16->FP32 GEMM, fixed 32768x32768x256.
// v3: back to 256 threads / 8 warps / 2 blocks per SM (the round-1 shape that measured best),
// but the block tile is now 64x256 instead of 128x128 so every C row run written per block is
// 1 KB instead of 512 B (fewer DRAM page activations per byte of the 4 GiB write stream).
// Warp tile 32x64 (2 m-frags x 8 n-frags = 64 accum regs), 2-stage cp.async, padded shared.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 64, BN = 256, BK = 32;
constexpr int THREADS = 256;
constexpr int PAD = 8;
constexpr int LDA = BK + PAD;          // 40 halves = 80 B
constexpr int LDB = BN + PAD;          // 264 halves = 528 B
constexpr int STAGES = 2;
constexpr int KITER = K / BK;          // 8
constexpr int WM = 32, WN = 64;        // warp tile
constexpr int MF = WM / 16;            // 2
constexpr int NF = WN / 8;             // 8
constexpr int KSTEP = BK / 16;         // 2
}  // namespace gk

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(NG)); }

__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                       unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                         unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void stg_cs_v2(float* p, float x, float y) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" ::"l"(p), "f"(x), "f"(y) : "memory");
}

__global__ void __launch_bounds__(gk::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    __shared__ __align__(16) __half As[STAGES][BM][LDA];
    __shared__ __align__(16) __half Bs[STAGES][BK][LDB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;   // 0..1 -> 32 rows
    const int wn = warp & 3;    // 0..3 -> 64 cols
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    const int a_r = tid >> 2, a_c = (tid & 3) << 3;    // A tile 64x32 halves, 1 chunk/thread
    const int b_r0 = tid >> 5, b_c0 = (tid & 31) << 3;  // B tile 32x256 halves, 4 chunks/thread

    auto load_stage = [&](int st, int k0) {
        cp_async16(smem_addr(&As[st][a_r][a_c]),
                   &A[(std::size_t)(bm + a_r) * K + k0 + a_c]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ci = tid + i * THREADS;
            const int r = ci >> 5, c = (ci & 31) << 3;
            cp_async16(smem_addr(&Bs[st][r][c]),
                       &B[(std::size_t)(k0 + r) * N + bn + c]);
        }
    };
    (void)b_r0; (void)b_c0;

    float acc[MF][NF][4];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < NF; ++j) {
            acc[i][j][0] = 0.f; acc[i][j][1] = 0.f;
            acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
        }

    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int lcol = (lane >> 4) * 8;

    load_stage(0, 0);
    cp_commit();

    for (int kb = 0; kb < KITER; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < KITER) {
            load_stage(st ^ 1, (kb + 1) * BK);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const unsigned sa = smem_addr(&As[st][0][0]) + ((wm * WM + lrow) * LDA + lcol) * 2;
        const unsigned sb = smem_addr(&Bs[st][0][0]) + (lrow * LDB + wn * WN + lcol) * 2;
#pragma unroll
        for (int ks = 0; ks < KSTEP; ++ks) {
            const int koff = ks * 32;   // 16 halves in bytes
            uint32_t af[MF][4];
            uint32_t bf[NF / 2][4];
#pragma unroll
            for (int mi = 0; mi < MF; ++mi)
                ldm_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], sa + mi * 16 * LDA * 2 + koff);
#pragma unroll
            for (int nj = 0; nj < NF / 2; ++nj)
                ldm_x4_t(bf[nj][0], bf[nj][1], bf[nj][2], bf[nj][3],
                         sb + ks * 16 * LDB * 2 + nj * 16 * 2);
#pragma unroll
            for (int mi = 0; mi < MF; ++mi)
#pragma unroll
                for (int nj = 0; nj < NF; ++nj)
                    mma16816(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                             af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                             bf[nj >> 1][(nj & 1) * 2], bf[nj >> 1][(nj & 1) * 2 + 1]);
        }
        __syncthreads();
    }

    const int srow = lane >> 2;
    const int scol = (lane & 3) * 2;
#pragma unroll
    for (int mi = 0; mi < MF; ++mi) {
        const int r0 = bm + wm * WM + mi * 16 + srow;
#pragma unroll
        for (int nj = 0; nj < NF; ++nj) {
            const int c0 = bn + wn * WN + nj * 8 + scol;
            float* p0 = C + (std::size_t)r0 * N + c0;
            stg_cs_v2(p0, acc[mi][nj][0], acc[mi][nj][1]);
            stg_cs_v2(p0 + (std::size_t)8 * N, acc[mi][nj][2], acc[mi][nj][3]);
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    const dim3 grid(N / BN, M / BM);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
