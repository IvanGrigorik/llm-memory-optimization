// FP16 x FP16 -> FP32 GEMM: mma.sync m16n8k16, cp.async 2-stage BK=64 pipeline, ldmatrix with XOR swizzle,
// fragment double-buffering inside each stage.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 8192, N = 28672, K = 8192;
constexpr int BM = 128, BN = 256, BK = 64, STAGES = 2, THREADS = 256;
constexpr int GROUP_M = 8;  // m-tiles per rasterization group (L2 reuse of A and B panels)
constexpr int KT = K / BK;
constexpr size_t SMEM_BYTES = (size_t)STAGES * (BM * BK + BK * BN) * 2;  // 96 KB dynamic
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "tiles must divide shape");
static_assert((M / BM) % GROUP_M == 0, "group must divide m-tiles");
}  // namespace gemm_baseline

namespace gemm_detail {
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int P>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(P) : "memory"); }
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
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
}  // namespace gemm_detail

// Each block: 128x256 tile, 8 warps as 2(M) x 4(N), warp tile 64x64 (4x8 mma tiles).
// A stage [128][64] halves: 128B rows, 16B chunks XOR-swizzled by row&7.
// B stage [64][256] halves: 512B rows, 16B chunks XOR-swizzled by row&7.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 1) gemm_kernel(const __half* __restrict__ A,
                                                                         const __half* __restrict__ B,
                                                                         float* __restrict__ C) {
    using namespace gemm_baseline;
    using namespace gemm_detail;
    extern __shared__ __align__(128) unsigned char smem_raw[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;

    // group-major rasterization: consecutive blocks share A row panels and B column panels
    const int tiles_n = N / BN;
    const int per_group = GROUP_M * tiles_n;
    const int bid = blockIdx.x;
    const int grp = bid / per_group;
    const int within = bid - grp * per_group;
    const int tm = grp * GROUP_M + within % GROUP_M;
    const int tn = within / GROUP_M;
    const int bm = tm * BM, bn = tn * BN;

    const uint32_t smem_base = smem_u32(smem_raw);
    constexpr uint32_t A_BYTES = BM * BK * 2;                  // 16 KB
    constexpr uint32_t STAGE_BYTES = (BM * BK + BK * BN) * 2;  // 48 KB

    auto load_stage = [&](int stage, int kt) {
        const uint32_t sA = smem_base + stage * STAGE_BYTES;
        const uint32_t sB = sA + A_BYTES;
        const int k0 = kt * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = tid + i * THREADS;
            const int row = t >> 3, c = t & 7;
            const __half* src = A + (size_t)(bm + row) * K + k0 + c * 8;
            cp_async16(sA + row * 128 + ((c ^ (row & 7)) << 4), src);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = tid + i * THREADS;
            const int row = t >> 5, c = t & 31;
            const __half* src = B + (size_t)(k0 + row) * N + bn + c * 8;
            cp_async16(sB + row * 512 + ((c ^ (row & 7)) << 4), src);
        }
    };

    // per-lane ldmatrix addressing (constant across k-steps except for the k offset)
    const int a_row0 = wm * 64 + (lane & 15);
    const int a_hi = lane >> 4;                       // 0 or 1: k-chunk within the k16 step
    const int b_krow0 = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int b_hi = lane >> 4;

    auto load_frags = [&](uint32_t sA, uint32_t sB, int ks, uint32_t (&a)[4][4], uint32_t (&b)[8][2]) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int row = a_row0 + mi * 16;
            const int c = ks * 2 + a_hi;
            ldsm_x4(a[mi], sA + row * 128 + ((c ^ (row & 7)) << 4));
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int krow = ks * 16 + b_krow0;
            const int c = wn * 8 + p * 2 + b_hi;
            uint32_t r[4];
            ldsm_x4_t(r, sB + krow * 512 + ((c ^ (krow & 7)) << 4));
            b[2 * p][0] = r[0];
            b[2 * p][1] = r[1];
            b[2 * p + 1][0] = r[2];
            b[2 * p + 1][1] = r[3];
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s);
        cp_async_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nk = kt + STAGES - 1;
            if (nk < KT) load_stage(nk % STAGES, nk);
            cp_async_commit();
        }
        const uint32_t sA = smem_base + (kt % STAGES) * STAGE_BYTES;
        const uint32_t sB = sA + A_BYTES;

        uint32_t a0[4][4], b0[8][2], a1[4][4], b1[8][2];
        load_frags(sA, sB, 0, a0, b0);
#pragma unroll
        for (int ks = 0; ks < BK / 16; ks += 2) {
            // ks even: prefetch ks+1 into set 1, compute set 0
            load_frags(sA, sB, ks + 1, a1, b1);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int nj = 0; nj < 8; ++nj) mma16816(acc[mi][nj], a0[mi], b0[nj]);
            if (ks + 2 < BK / 16) load_frags(sA, sB, ks + 2, a0, b0);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int nj = 0; nj < 8; ++nj) mma16816(acc[mi][nj], a1[mi], b1[nj]);
        }
    }

    // direct float2 stores: each 4-lane quad writes 32 contiguous bytes per row
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            const int row = bm + wm * 64 + mi * 16 + (lane >> 2);
            const int col = bn + wn * 64 + nj * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(C + (size_t)row * N + col) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
            *reinterpret_cast<float2*>(C + (size_t)(row + 8) * N + col) =
                make_float2(acc[mi][nj][2], acc[mi][nj][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const int blocks = (M / BM) * (N / BN);
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    gemm_kernel<<<blocks, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
