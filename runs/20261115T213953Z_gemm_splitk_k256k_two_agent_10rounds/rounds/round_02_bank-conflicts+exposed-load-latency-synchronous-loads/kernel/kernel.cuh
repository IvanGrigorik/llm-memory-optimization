// Round 2 rewrite of round 1 (128x128x32 wmma, 3-stage cp.async, split-K=2).
// Strategies applied here:
//   * Bank conflicts: shared A/B tiles are XOR-swizzled instead of padded, so each
//     ldmatrix wavefront (8 rows x 16 B) and each cp.async 16 B store lands on 32
//     distinct banks.  The swizzle needs no padding, so a stage is exactly 24 KB.
//   * Exposed load latency: 4-stage cp.async pipeline (wait_group(2)) over those
//     padding-free stages (96 KB total) plus 16 warps (512 threads) instead of 8,
//     so the global->shared traffic overlaps the mma work with twice the warps.
//   * Also: 128x256 block tile and split-K=4 (128 blocks) cut the read traffic per
//     FLOP, and the epilogue fires red.global.add.f32 straight from the
//     accumulator registers (no shared-memory round trip, no bank conflicts).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;   // the only shape handled here
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 512;                    // 16 warps
constexpr int WM = 4, WN = 4;                   // warp grid 4 x 4
constexpr int WTM = BM / WM;                    // 32 rows per warp
constexpr int WTN = BN / WN;                    // 64 cols per warp
constexpr int MF = WTM / 16;                    // 2 m16 A fragments
constexpr int NF = WTN / 8;                     // 8 m16n8 accumulators
constexpr int NG = NF / 2;                      // 4 ldmatrix.x4.trans groups
constexpr int SPLIT = 4;                        // split-K slabs
constexpr int KD = K / SPLIT;
constexpr int KTILES = KD / BK;                 // 2048 k-tiles per block
constexpr int STAGES = 4;                       // cp.async pipeline depth
constexpr int AROW = BK;                        // 32 halves (64 B) per A row
constexpr int BROW = BN;                        // 256 halves (512 B) per B row
constexpr int ASZ = BM * AROW;                  // 4096 halves = 8 KB
constexpr int BSZ = BK * BROW;                  // 8192 halves = 16 KB
constexpr int SMEM_HALVES = STAGES * (ASZ + BSZ);
constexpr int SMEM_BYTES = SMEM_HALVES * static_cast<int>(sizeof(__half));
static_assert(M % BM == 0 && N % BN == 0 && K % (SPLIT * BK) == 0, "shape/tile mismatch");
static_assert(SMEM_BYTES + 16 <= 101376, "shared memory budget");
}  // namespace gemm_cfg

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int NW>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(NW)); }

// 16x16 half tile, row-major: registers a0..a3 = m16n8k16 A operand.
__device__ __forceinline__ void ldm_x4(uint32_t (&d)[4], const void* addr) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(s));
}
// 16(k) x 16(n) half tile, row-major: registers d0,d1 = n 0-7 B operand, d2,d3 = n 8-15.
__device__ __forceinline__ void ldm_x4t(uint32_t (&d)[4], const void* addr) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(s));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4],
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red_add_f32(float* p, float v) {
    asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

// C[M,N] = A[M,K] * B[K,N], row-major.  Each block owns a 128x256 tile of C and a
// contiguous K/SPLIT slab; the SPLIT partial tiles are combined with FP32 global
// reductions (C is zeroed by the launcher on the same stream).
__global__ void __launch_bounds__(gemm_cfg::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_cfg;

    extern __shared__ char smem_raw[];
    __half* smem = reinterpret_cast<__half*>((reinterpret_cast<std::uintptr_t>(smem_raw) + 15u) &
                                             ~static_cast<std::uintptr_t>(15u));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kb0 = blockIdx.z * KD;

    // ---- cp.async coordinates -------------------------------------------------
    // A tile: 128 rows x 4 chunks of 8 halves -> 512 chunks, one per thread.
    const int a_row = tid >> 2;
    const int a_ch = tid & 3;
    const int a_soff = a_row * AROW + ((a_ch ^ ((a_row >> 1) & 3)) << 3);
    const __half* a_gptr = A + static_cast<size_t>(bm + a_row) * K + a_ch * 8;
    // B tile: 32 rows x 32 chunks -> 1024 chunks, two per thread (one full row/warp).
    const int b_row = tid >> 5;
    const int b_ch = tid & 31;
    const int b_soff0 = b_row * BROW + ((b_ch ^ (b_row & 7)) << 3);
    const int b_soff1 = (b_row + 16) * BROW + ((b_ch ^ (b_row & 7)) << 3);
    const __half* b_gptr0 = B + bn + static_cast<size_t>(b_row) * N + b_ch * 8;
    const __half* b_gptr1 = b_gptr0 + static_cast<size_t>(16) * N;

    auto issue = [&](int stage, int kb) {
        __half* as = smem + stage * ASZ;
        __half* bs = smem + STAGES * ASZ + stage * BSZ;
        const size_t kbA = static_cast<size_t>(kb);
        const size_t kbB = static_cast<size_t>(kb) * N;
        cp_async16(as + a_soff, a_gptr + kbA);
        cp_async16(bs + b_soff0, b_gptr0 + kbB);
        cp_async16(bs + b_soff1, b_gptr1 + kbB);
    };

    // ---- swizzled ldmatrix addresses (constant per lane) ----------------------
    const int lrow = (lane & 7) + (((lane >> 3) & 1) << 3);   // 0..15 within a 16-row block
    const int hi = lane >> 4;                                 // 0/1: 16-B chunk offset
    const int bmask = lane & 7;                               // krow & 7 is lane-invariant

    int aOff0[MF], aOff1[MF];
#pragma unroll
    for (int i = 0; i < MF; ++i) {
        const int row = wm * WTM + i * 16 + lrow;
        const int m = (row >> 1) & 3;
        aOff0[i] = row * AROW + ((hi ^ m) << 3);
        aOff1[i] = row * AROW + (((2 + hi) ^ m) << 3);
    }
    int bOff[NG], bOffK[NG];
#pragma unroll
    for (int j = 0; j < NG; ++j) {
        const int c = wn * 8 + j * 2 + hi;
        bOff[j] = lrow * BROW + ((c ^ bmask) << 3);
        bOffK[j] = bOff[j] + 16 * BROW;
    }

    uint32_t af[MF][4];
    uint32_t bf[NG][4];
    float acc[MF][NF][4];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < NF; ++j)
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[i][j][d] = 0.0f;

    // prologue: STAGES-1 tiles in flight
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue(s, kb0 + s * BK);
        cp_async_commit();
    }

    for (int t = 0; t < KTILES; ++t) {
        cp_async_wait<STAGES - 2>();   // tile t is resident, STAGES-2 still in flight
        __syncthreads();
        const int ntl = t + STAGES - 1;
        if (ntl < KTILES) issue(ntl % STAGES, kb0 + ntl * BK);
        cp_async_commit();

        const int stage = t % STAGES;
        const __half* as = smem + stage * ASZ;
        const __half* bs = smem + STAGES * ASZ + stage * BSZ;
#pragma unroll
        for (int s = 0; s < BK / 16; ++s) {   // two 16-deep k steps per k-tile
#pragma unroll
            for (int i = 0; i < MF; ++i) ldm_x4(af[i], as + (s ? aOff1[i] : aOff0[i]));
#pragma unroll
            for (int j = 0; j < NG; ++j) ldm_x4t(bf[j], bs + (s ? bOffK[j] : bOff[j]));
#pragma unroll
            for (int i = 0; i < MF; ++i)
#pragma unroll
                for (int j = 0; j < NG; ++j) {
                    mma16816(acc[i][2 * j], af[i], bf[j][0], bf[j][1]);
                    mma16816(acc[i][2 * j + 1], af[i], bf[j][2], bf[j][3]);
                }
        }
    }

    cp_async_wait<0>();

    // epilogue: straight from the accumulator registers into C
    const int r0 = bm + wm * WTM + (lane >> 2);
    const int c0 = bn + wn * WTN + 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < NF; ++j) {
            float* pa = C + static_cast<size_t>(r0 + i * 16) * N + (c0 + j * 8);
            red_add_f32(pa, acc[i][j][0]);
            red_add_f32(pa + 1, acc[i][j][1]);
            red_add_f32(pa + 8 * N, acc[i][j][2]);
            red_add_f32(pa + 8 * N + 1, acc[i][j][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             SMEM_BYTES + 16);
        attr_set = true;
    }
    // split-K partials are combined with reductions, so C must start at zero
    cudaMemsetAsync(C, 0, static_cast<size_t>(M) * N * sizeof(float), stream);
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES + 16, stream>>>(A, B, C);
}
