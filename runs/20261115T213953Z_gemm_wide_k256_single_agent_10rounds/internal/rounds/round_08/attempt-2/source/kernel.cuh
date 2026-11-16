// FP16xFP16->FP32 GEMM, fixed 32768x32768x256.
// v8: 128x256 tile (read traffic 1.5x per output byte) + round-7 epilogue (per-warp 16x32 staging
// tile, one full 128 B C line per 512 B st.global.wt.v4). 512 threads, 16 warps (2x8), warp tile
// 64x32, 3-stage cp.async, one __syncthreads per k-iteration (wait -> barrier -> prefetch -> compute).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 512;
constexpr int PAD = 8;
constexpr int LDA = BK + PAD;      // 40 halves = 80 B
constexpr int LDB = BN + PAD;      // 264 halves = 528 B
constexpr int STAGES = 3;
constexpr int KITER = K / BK;      // 8
constexpr int WM = 64, WN = 32;
constexpr int MF = WM / 16;        // 4
constexpr int NF = WN / 8;         // 4
constexpr int KSTEP = BK / 16;     // 2
constexpr int STG_LD = 40;         // staging stride in floats
constexpr int A_STAGE = BM * LDA;  // halves
constexpr int B_STAGE = BK * LDB;  // halves
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * 2;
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
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                         unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void stg_wt_v4(float* p, float x, float y, float z, float w) {
    asm volatile("st.global.wt.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(x), "f"(y), "f"(z),
                 "f"(w) : "memory");
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    extern __shared__ __align__(16) __half smem[];
    __half* As = smem;
    __half* Bs = smem + STAGES * A_STAGE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 3;   // 0..1 -> 64 rows
    const int wn = warp & 7;    // 0..7  -> 32 cols
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    const int a_r = tid >> 2, a_c = (tid & 3) << 3;                  // A: 1 chunk/thread
    const int b_r0 = tid >> 5, b_c0 = (tid & 31) << 3;               // B: 2 chunks/thread
    const int b_r1 = (tid + THREADS) >> 5, b_c1 = ((tid + THREADS) & 31) << 3;

    auto load_it = [&](int st, int it) {
        const int k0 = (it & 7) * BK;
        __half* as = As + st * A_STAGE;
        __half* bs = Bs + st * B_STAGE;
        cp_async16(smem_addr(&as[a_r * LDA + a_c]), &A[(std::size_t)(bm + a_r) * K + k0 + a_c]);
        cp_async16(smem_addr(&bs[b_r0 * LDB + b_c0]),
                   &B[(std::size_t)(k0 + b_r0) * N + bn + b_c0]);
        cp_async16(smem_addr(&bs[b_r1 * LDB + b_c1]),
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

    load_it(0, 0);
    cp_commit();
    load_it(1, 1);
    cp_commit();

    for (int it = 0; it < KITER; ++it) {
        const int st = it % STAGES;
        if (it + 1 < KITER) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if (it + 2 < KITER) {
            load_it((it + 2) % STAGES, it + 2);
            cp_commit();
        }
        const unsigned sa = smem_addr(As + st * A_STAGE) + a_off;
        const unsigned sb = smem_addr(Bs + st * B_STAGE) + b_off;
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
    }
    __syncthreads();   // A/B shared dead from here on

    float* stg = reinterpret_cast<float*>(smem) + warp * (16 * STG_LD);
    const int prow = lane >> 2;
    const int pcol = (lane & 3) * 2;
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
            const int L = q * 128 + lane * 4;
            const int rr = L >> 5, cc = L & 31;
            const float4 v = *reinterpret_cast<const float4*>(stg + rr * STG_LD + cc);
            const int gr = bm + wm * WM + mi * 16 + rr;
            const int gc = bn + wn * WN + cc;
            stg_wt_v4(C + (std::size_t)gr * N + gc, v.x, v.y, v.z, v.w);
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        init = true;
    }
    const dim3 grid(N / BN, M / BM);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
