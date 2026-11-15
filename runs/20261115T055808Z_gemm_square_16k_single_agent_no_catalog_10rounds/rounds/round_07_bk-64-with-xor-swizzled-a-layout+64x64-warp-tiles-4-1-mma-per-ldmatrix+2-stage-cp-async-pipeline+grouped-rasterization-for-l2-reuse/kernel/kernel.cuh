// FP16 x FP16 -> FP32 GEMM, 16384^3. 128x256x64 tile, 8 warps of 64x64.
// A tile is XOR-swizzled (no padding, 8 chunks/row, key = lane%8 so it is a
// thread constant) which frees enough shared memory for BK=64 with 2 stages:
// half the barriers / loop overhead per FLOP, 128 mma per warp per iteration.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 16384, N = 16384, K = 16384;   // the only shape handled
constexpr int BM = 128, BN = 256, BK = 64;       // block tile / k step
constexpr int THREADS = 256;                     // 8 warps
constexpr int STAGES = 2;
constexpr int LDA = BK;                          // swizzled A: row = 8 chunks
constexpr int LDB = BN + 8;                      // padded B row stride (halfs)
constexpr int ASZ = BM * LDA;                    // halfs per A stage
constexpr int BSZ = BK * LDB;                    // halfs per B stage
constexpr int SMEM_BYTES = STAGES * (ASZ + BSZ) * 2;
constexpr int KS = BK / 16;                      // k-steps per iteration (4)
constexpr int WM = 2, WN = 4;                    // warp grid 2x4
constexpr int WT_M = BM / WM;                    // 64 rows per warp
constexpr int WT_N = BN / WN;                    // 64 cols per warp
constexpr int MT = WT_M / 16;                    // m16 tiles per warp (4)
constexpr int NT = WT_N / 8;                     // n8 tiles per warp (8)
constexpr int GROUP_M = 8;                       // rasterization group (m blocks)
constexpr int NPM = M / BM;
constexpr int NPN = N / BN;
constexpr int NUM_K = K / BK;
constexpr int ACPR = BK / 8;                     // 16B chunks per A row
constexpr int BCPR = BN / 8;                     // 16B chunks per B row
constexpr int A_CHUNKS = BM * ACPR;
constexpr int B_CHUNKS = BK * BCPR;
static_assert(A_CHUNKS % THREADS == 0 && B_CHUNKS % THREADS == 0, "copy must divide evenly");
static_assert(SMEM_BYTES <= 101376, "shared memory budget");
}  // namespace gemm_opt

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NN>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NN)); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A slice: swizzled store (chunk ^ (row&7)) so the 8 rows of an ldmatrix hit 8 banks.
__device__ __forceinline__ void copy_a(uint32_t ad, const __half* __restrict__ A, int bm, int k0, int tid) {
    using namespace gemm_opt;
#pragma unroll
    for (int it = 0; it < A_CHUNKS / THREADS; ++it) {
        const int c = tid + it * THREADS;
        const int r = c / ACPR, ci = c % ACPR;
        const uint32_t dst = ad + (uint32_t)((r * LDA + (ci ^ (r & 7)) * 8) << 1);
        cp_async16(dst, A + (std::size_t)(bm + r) * K + (k0 + ci * 8));
    }
}
__device__ __forceinline__ void copy_b(uint32_t bd, const __half* __restrict__ B, int bn, int k0, int tid) {
    using namespace gemm_opt;
#pragma unroll
    for (int it = 0; it < B_CHUNKS / THREADS; ++it) {
        const int c = tid + it * THREADS;
        const int r = c / BCPR, cc = (c % BCPR) * 8;
        cp_async16(bd + (uint32_t)((r * LDB + cc) << 1), B + (std::size_t)(k0 + r) * N + (bn + cc));
    }
}

__global__ void __launch_bounds__(gemm_opt::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                               const __half* __restrict__ B,
                                                               float* __restrict__ C) {
    using namespace gemm_opt;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * ASZ;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Grouped rasterization: consecutive blocks walk down GROUP_M rows of a group.
    const int pid = blockIdx.x;
    const int gid = pid / (GROUP_M * NPN);
    const int rem = pid % (GROUP_M * NPN);
    const int pid_m = gid * GROUP_M + (rem & (GROUP_M - 1));
    const int pid_n = rem / GROUP_M;
    const int bm = pid_m * BM, bn = pid_n * BN;

    const uint32_t asBase = smem_u32(As);
    const uint32_t bsBase = smem_u32(Bs);

    // Per-thread ldmatrix source offsets (bytes, relative to a stage base).
    const int mi = lane >> 3, lr = lane & 7;
    const int a_row_b = ((warp / WN) * WT_M + lr + 8 * (mi >> 1)) * LDA * 2;  // row part
    const int a_hi = mi & 1;                                                 // chunk parity
    const int b_off = ((lr + 8 * (mi & 1)) * LDB + (warp % WN) * WT_N + 8 * (mi >> 1)) * 2;

    copy_a(asBase, A, bm, 0, tid);
    copy_b(bsBase, B, bn, 0, tid);
    cp_commit();

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int nn = 0; nn < NT; ++nn)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][nn][r] = 0.0f;

    for (int kk = 0; kk < NUM_K; ++kk) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kk + STAGES - 1;
        if (nk < NUM_K) {
            const int ns = nk % STAGES;
            copy_a(asBase + (uint32_t)(ns * ASZ * 2), A, bm, nk * BK, tid);
            copy_b(bsBase + (uint32_t)(ns * BSZ * 2), B, bn, nk * BK, tid);
        }
        cp_commit();

        const uint32_t sa = asBase + (uint32_t)((kk % STAGES) * ASZ * 2);
        const uint32_t sb = bsBase + (uint32_t)((kk % STAGES) * BSZ * 2);

        uint32_t fa[MT][4];
        uint32_t fb[4][4];
#pragma unroll
        for (int j = 0; j < KS; ++j) {
#pragma unroll
            for (int i = 0; i < MT; ++i)   // swizzled chunk = ((lane&1) + 2j) ^ (lane&7)
                ldsm_x4(fa[i], sa + (uint32_t)(a_row_b + i * 16 * LDA * 2 + (((a_hi + 2 * j) ^ lr) * 16)));
            ldsm_x4t(fb[0], sb + (uint32_t)(b_off + (j * 16 * LDB) * 2));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < 3) ldsm_x4t(fb[q + 1], sb + (uint32_t)(b_off + (j * 16 * LDB + (q + 1) * 16) * 2));
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const uint32_t ar[4] = {fa[i][0], fa[i][2], fa[i][1], fa[i][3]};
                    mma16816(acc[i][2 * q], ar, fb[q][0], fb[q][1]);
                    mma16816(acc[i][2 * q + 1], ar, fb[q][2], fb[q][3]);
                }
            }
        }
    }
    cp_wait<0>();

    // Epilogue: float2 stores straight from the accumulator layout.
    const int g = lane >> 2;
    const int tc = (lane & 3) << 1;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int row0 = bm + (warp / WN) * WT_M + i * 16 + g;
#pragma unroll
        for (int nn = 0; nn < NT; ++nn) {
            const int col = bn + (warp % WN) * WT_N + nn * 8 + tc;
            *reinterpret_cast<float2*>(C + (std::size_t)row0 * N + col) =
                make_float2(acc[i][nn][0], acc[i][nn][1]);
            *reinterpret_cast<float2*>(C + (std::size_t)(row0 + 8) * N + col) =
                make_float2(acc[i][nn][2], acc[i][nn][3]);
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    gemm_kernel<<<NPM * NPN, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
