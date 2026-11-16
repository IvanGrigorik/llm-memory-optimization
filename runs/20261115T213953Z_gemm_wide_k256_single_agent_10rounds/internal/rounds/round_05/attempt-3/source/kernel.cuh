// FP16xFP16->FP32 GEMM, fixed 32768x32768x256.
// v5b: round-1 structure (128x128 tile, 256 threads, 8 warps, 2 blocks/SM, 2-stage cp.async),
// plus 128-bit stores: each warp stages a 16x32 float chunk in its own shared tile (reusing the
// dead A/B shared arrays) so every C line is written by one fully coalesced 512 B
// st.global.cs.v4 request instead of four 32 B sector stores.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;
constexpr int PAD = 8;
constexpr int LDA = BK + PAD;          // 40 halves = 80 B
constexpr int LDB = BN + PAD;          // 136 halves = 272 B
constexpr int STAGES = 2;
constexpr int KITER = K / BK;          // 8
constexpr int WM = 64, WN = 32;
constexpr int MF = WM / 16;            // 4
constexpr int NF = WN / 8;             // 4
constexpr int KSTEP = BK / 16;         // 2
constexpr int STG_LD = 36;             // staging stride in floats (16 B aligned)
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
__device__ __forceinline__ void stg_cs_v4(float* p, float x, float y, float z, float w) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(x), "f"(y), "f"(z),
                 "f"(w)
                 : "memory");
}

__global__ void __launch_bounds__(gk::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    __shared__ __align__(16) __half As[STAGES][BM][LDA];
    __shared__ __align__(16) __half Bs[STAGES][BK][LDB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;   // 0..1 -> 64 rows
    const int wn = warp & 3;    // 0..3  -> 32 cols
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    // A tile 128x32 halves = 512 chunks, B tile 32x128 halves = 512 chunks: 2 of each per thread
    const int a_r0 = tid >> 2, a_c0 = (tid & 3) << 3;
    const int a_r1 = (tid + THREADS) >> 2, a_c1 = ((tid + THREADS) & 3) << 3;
    const int b_r0 = tid >> 4, b_c0 = (tid & 15) << 3;
    const int b_r1 = (tid + THREADS) >> 4, b_c1 = ((tid + THREADS) & 15) << 3;

    auto load_stage = [&](int st, int k0) {
        cp_async16(smem_addr(&As[st][a_r0][a_c0]),
                   &A[(std::size_t)(bm + a_r0) * K + k0 + a_c0]);
        cp_async16(smem_addr(&As[st][a_r1][a_c1]),
                   &A[(std::size_t)(bm + a_r1) * K + k0 + a_c1]);
        cp_async16(smem_addr(&Bs[st][b_r0][b_c0]),
                   &B[(std::size_t)(k0 + b_r0) * N + bn + b_c0]);
        cp_async16(smem_addr(&Bs[st][b_r1][b_c1]),
                   &B[(std::size_t)(k0 + b_r1) * N + bn + b_c1]);
    };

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
    const int a_off = ((wm * WM + lrow) * LDA + lcol) * 2;
    const int b_off = (lrow * LDB + wn * WN + lcol) * 2;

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

        const unsigned sa = smem_addr(&As[st][0][0]) + a_off;
        const unsigned sb = smem_addr(&Bs[st][0][0]) + b_off;
#pragma unroll
        for (int ks = 0; ks < KSTEP; ++ks) {
            uint32_t af[MF][4];
            uint32_t bf[2][4];
#pragma unroll
            for (int mi = 0; mi < MF; ++mi)
                ldm_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                       sa + mi * 16 * LDA * 2 + ks * 32);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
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

    // epilogue: A/B shared is dead -> per-warp 16x32 staging tile, then 512 B coalesced stores
    float* stg = reinterpret_cast<float*>(&As[0][0][0]) + warp * (16 * STG_LD);
    const int prow = lane >> 2;          // 0..7 (and +8)
    const int pcol = (lane & 3) * 2;     // 0,2,4,6
#pragma unroll
    for (int mi = 0; mi < MF; ++mi) {
#pragma unroll
        for (int nj = 0; nj < NF; ++nj) {
            float* p0 = stg + prow * STG_LD + pcol + nj * 8;
            *reinterpret_cast<float2*>(p0) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
            float* p1 = p0 + 8 * STG_LD;
            *reinterpret_cast<float2*>(p1) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
        }
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int L = q * 128 + lane * 4;   // 0..511 floats of the 16x32 chunk
            const int rr = L >> 5, cc = L & 31;
            const float4 v = *reinterpret_cast<const float4*>(stg + rr * STG_LD + cc);
            const int gr = bm + wm * WM + mi * 16 + rr;
            const int gc = bn + wn * WN + cc;
            stg_cs_v4(C + (std::size_t)gr * N + gc, v.x, v.y, v.z, v.w);
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    const dim3 grid(N / BN, M / BM);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
