#pragma once
// Round 10 rewrite of round 4 (128x256x32, 16 warps, 4-stage cp.async, split-K=4).
// Strategies: Producer-consumer conflicts + Exposed load latency.
//  * Producer-consumer conflicts: pipeline deepened from 2 to 3 tiles in flight at the
//    same 96 KB. The boundary refill now targets the buffer the barrier just released
//    (tile t+STAGES, buffer t%STAGES) and the boundary wait is wait_group(STAGES-2)=2.
//    Groups retire in commit order, so "at most 2 pending" still guarantees tile t+1 is
//    resident while tiles t+2 and t+3 keep streaming: 72 KB in flight per block (~3 k
//    tiles of lead) instead of 48 KB.
//  * Exposed load latency: unchanged cross-tile ldmatrix prefetch; the step-0 fragments
//    of tile t+1 issue right after the barrier into the shadow of the 16 queued step-1 mma.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 512;
constexpr int WM = 4, WN = 4;
constexpr int WTM = BM / WM;
constexpr int WTN = BN / WN;
constexpr int MF = WTM / 16;
constexpr int NF = WTN / 8;
constexpr int NG = NF / 2;
constexpr int SPLIT = 4;
constexpr int KD = K / SPLIT;
constexpr int KTILES = KD / BK;
constexpr int STAGES = 4;
constexpr int AROW = BK;
constexpr int BROW = BN;
constexpr int ASZ = BM * AROW;
constexpr int BSZ = BK * BROW;
constexpr int SMEM_HALVES = STAGES * (ASZ + BSZ);
constexpr int SMEM_BYTES = SMEM_HALVES * static_cast<int>(sizeof(__half));
constexpr int A_ROW_STEP = 16 * AROW * 2;
constexpr int B_K_STEP = 16 * BROW * 2;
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

template <int OFF>
__device__ __forceinline__ void ldm_x4(uint32_t (&d)[4], const void* addr) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(s), "n"(OFF));
}
template <int OFF>
__device__ __forceinline__ void ldm_x4t(uint32_t (&d)[4], const void* addr) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+%5];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(s), "n"(OFF));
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

    // cp.async source/destination coordinates (XOR swizzled, 16 B per chunk)
    const int a_row = tid >> 2;
    const int a_ch = tid & 3;
    const int a_soff = a_row * AROW + ((a_ch ^ ((a_row >> 1) & 3)) << 3);
    const __half* a_gptr = A + static_cast<size_t>(bm + a_row) * K + a_ch * 8;
    const int b_row = tid >> 5;
    const int b_ch = tid & 31;
    const int b_soff0 = b_row * BROW + ((b_ch ^ (b_row & 7)) << 3);
    const __half* b_gptr0 = B + bn + static_cast<size_t>(b_row) * N + b_ch * 8;
    const __half* b_gptr1 = b_gptr0 + static_cast<size_t>(16) * N;

    auto issue = [&](int stage, int kb) {
        __half* as = smem + stage * ASZ;
        __half* bs = smem + STAGES * ASZ + stage * BSZ;
        const size_t kbA = static_cast<size_t>(kb);
        const size_t kbB = static_cast<size_t>(kb) * N;
        cp_async16(as + a_soff, a_gptr + kbA);
        cp_async16(bs + b_soff0, b_gptr0 + kbB);
        cp_async16(bs + b_soff0 + 16 * BROW, b_gptr1 + kbB);
    };

    // swizzled ldmatrix addresses (constant per lane)
    const int lrow = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int hi = lane >> 4;
    const int bmask = lane & 7;

    const int a_row0 = wm * WTM + lrow;
    const int am = (a_row0 >> 1) & 3;
    const int aBase = a_row0 * AROW + ((hi ^ am) << 3);
    const int aBaseK = aBase + ((am < 2) ? 16 : -16);
    int bOff[NG];
#pragma unroll
    for (int j = 0; j < NG; ++j) {
        const int c = wn * 8 + j * 2 + hi;
        bOff[j] = lrow * BROW + ((c ^ bmask) << 3);
    }

    uint32_t af[MF][4];
    uint32_t bf[2][NG][4];          // [0] = step 0 / next tile, [1] = step 1
    float acc[MF][NF][4];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < NF; ++j)
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[i][j][d] = 0.0f;

    // prologue: STAGES tiles in flight (3 ahead of the tile being consumed)
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        issue(s, kb0 + s * BK);
        cp_async_commit();
    }
    cp_async_wait<STAGES - 1>();   // tile 0 resident, tiles 1-3 still in flight
    __syncthreads();
    ldm_x4<0>(af[0], smem + aBase);
    ldm_x4<A_ROW_STEP>(af[1], smem + aBase);
#pragma unroll
    for (int j = 0; j < NG; ++j) ldm_x4t<0>(bf[0][j], smem + STAGES * ASZ + bOff[j]);

    for (int t = 0; t < KTILES; ++t) {
        const int stage = t % STAGES;
        const __half* as = smem + stage * ASZ;
        const __half* bs = smem + STAGES * ASZ + stage * BSZ;

        // k step 0: fragments prefetched at the end of the previous iteration
#pragma unroll
        for (int i = 0; i < MF; ++i)
#pragma unroll
            for (int j = 0; j < NG; ++j) {
                mma16816(acc[i][2 * j], af[i], bf[0][j][0], bf[0][j][1]);
                mma16816(acc[i][2 * j + 1], af[i], bf[0][j][2], bf[0][j][3]);
            }

        // k step 1: shared loads issued while the step-0 mma drain
        ldm_x4<0>(af[0], as + aBaseK);
        ldm_x4<A_ROW_STEP>(af[1], as + aBaseK);
#pragma unroll
        for (int j = 0; j < NG; ++j) ldm_x4t<B_K_STEP>(bf[1][j], bs + bOff[j]);
#pragma unroll
        for (int i = 0; i < MF; ++i)
#pragma unroll
            for (int j = 0; j < NG; ++j) {
                mma16816(acc[i][2 * j], af[i], bf[1][j][0], bf[1][j][1]);
                mma16816(acc[i][2 * j + 1], af[i], bf[1][j][2], bf[1][j][3]);
            }

        // tile boundary: wait for tile t+1 (t+2/t+3 stay in flight), release and refill
        // the buffer just consumed (tile t+STAGES lands in buffer t%STAGES), then
        // prefetch tile t+1 step-0 fragments behind the queued step-1 mma.
        if (t + 1 < KTILES) {
            cp_async_wait<STAGES - 2>();
            __syncthreads();
            const int ntl = t + STAGES;
            if (ntl < KTILES) issue(stage, kb0 + ntl * BK);
            cp_async_commit();
            const int ns = (t + 1) % STAGES;
            const __half* as1 = smem + ns * ASZ;
            const __half* bs1 = smem + STAGES * ASZ + ns * BSZ;
            ldm_x4<0>(af[0], as1 + aBase);
            ldm_x4<A_ROW_STEP>(af[1], as1 + aBase);
#pragma unroll
            for (int j = 0; j < NG; ++j) ldm_x4t<0>(bf[0][j], bs1 + bOff[j]);
        }
    }

    cp_async_wait<0>();

    // epilogue: sector-aligned red.global.add.f32 straight from the accumulators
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
