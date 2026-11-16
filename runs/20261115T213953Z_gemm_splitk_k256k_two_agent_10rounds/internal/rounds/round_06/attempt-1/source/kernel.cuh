// Round 6 rewrite of round 4 (128x256x32, 16 warps, 4-stage cp.async, split-K=4).
// Strategy applied: Exposed load latency (synchronous loads).
//   * The tile-boundary sequence keeps round 4's placement (the producer block sits at the
//     end of the iteration, behind the 16 queued step-1 mma), but the next tile's six
//     ldmatrix are now issued *first* after the barrier and the three cp.async + commit
//     are issued last, so the shared loads that the loop-back mma depend on start ~20
//     cycles earlier and the async refill fills the gap in front of them.
//   * The last k tile is peeled out of the loop, so the hot loop carries no
//     `t + 1 < KTILES` predicate on the producer block or on the prefetch (branch-free
//     steady state, one __syncthreads per k tile as before).
//   * wait_group(1) still keeps two 24 KB tiles (2 k tiles, ~6.5 us) in flight, far more
//     than the DRAM latency, so the wait itself never stalls.
// Unchanged: 128x256x32 tile, 16 warps (32x64 warp tile, 64 accumulators), XOR swizzle,
// 4 stages / 96 KB smem, split-K=4 with the red.global.add.f32 epilogue, and the same
// register budget (af 8 + bf 32 + acc 64) so there are no spills.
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
constexpr int A_ROW_STEP = 16 * AROW * 2;       // 1024 B: A fragment i=1
constexpr int B_K_STEP = 16 * BROW * 2;         // 8192 B: B k step 1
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

// 16x16 half tile, row-major: registers d0..d3 = m16n8k16 A operand.
template <int OFF>
__device__ __forceinline__ void ldm_x4(uint32_t (&d)[4], const void* addr) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(s), "n"(OFF));
}
// 16(k) x 16(n) half tile, row-major: d0,d1 = n 0-7 B operand, d2,d3 = n 8-15.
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
    // B tile: 32 rows x 32 chunks -> 1024 chunks, two per thread.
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

    // ---- swizzled ldmatrix addresses (constant per lane) ----------------------
    const int lrow = (lane & 7) + (((lane >> 3) & 1) << 3);   // 0..15 inside a 16-row block
    const int hi = lane >> 4;                                 // 0/1: 16-B chunk offset
    const int bmask = lane & 7;

    // A: the swizzle chunk is the same for fragment i=0 and i=1 (16 rows apart), so
    // one base register plus an immediate covers both; k step 1 shifts the chunk by 2.
    const int a_row0 = wm * WTM + lrow;
    const int am = (a_row0 >> 1) & 3;
    const int aBase = a_row0 * AROW + ((hi ^ am) << 3);
    const int aBaseK = aBase + ((am < 2) ? 16 : -16);
    // B: one base per ldmatrix.x4.trans group, k step 1 is an immediate away.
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

    // prologue: STAGES-1 tiles in flight, then the step-0 fragments of tile 0
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue(s, kb0 + s * BK);
        cp_async_commit();
    }
    cp_async_wait<STAGES - 2>();   // tile 0 resident, tiles 1-2 still in flight
    __syncthreads();
    ldm_x4<0>(af[0], smem + aBase);
    ldm_x4<A_ROW_STEP>(af[1], smem + aBase);
#pragma unroll
    for (int j = 0; j < NG; ++j) ldm_x4t<0>(bf[0][j], smem + STAGES * ASZ + bOff[j]);

    // steady state: every iteration but the last refills a stage and prefetches the next
    // tile's step-0 fragments, so the loop body itself is branch free.
    for (int t = 0; t < KTILES - 1; ++t) {
        const int stage = t % STAGES;
        const __half* as = smem + stage * ASZ;
        const __half* bs = smem + STAGES * ASZ + stage * BSZ;

        // k step 0: fragments were prefetched at the end of the previous iteration
#pragma unroll
        for (int i = 0; i < MF; ++i)
#pragma unroll
            for (int j = 0; j < NG; ++j) {
                mma16816(acc[i][2 * j], af[i], bf[0][j][0], bf[0][j][1]);
                mma16816(acc[i][2 * j + 1], af[i], bf[0][j][2], bf[0][j][3]);
            }

        // k step 1: shared loads go out while the step-0 mma drain
        ldm_x4<0>(af[0], as + aBaseK);
        ldm_x4<A_ROW_STEP>(af[1], as + aBaseK);
#pragma unroll
        for (int j = 0; j < NG; ++j) ldm_x4t<B_K_STEP>(bf[1][j], bs + bOff[j]);

        // producer side at the tile boundary, behind the 16 queued step-1 mma:
        // wait for tile t+1, release the stage tile t+3 overwrites, refill it, and
        // prefetch tile t+1's step-0 fragments (bf[0] is dead, af is dead after
        // the step-1 ldmatrix above).
        cp_async_wait<1>();        // tile t+1 resident, tile t+2 still in flight
        __syncthreads();
        const int ns = (t + 1) % STAGES;
        const __half* as1 = smem + ns * ASZ;
        const __half* bs1 = smem + STAGES * ASZ + ns * BSZ;
        ldm_x4<0>(af[0], as1 + aBase);
        ldm_x4<A_ROW_STEP>(af[1], as1 + aBase);
#pragma unroll
        for (int j = 0; j < NG; ++j) ldm_x4t<0>(bf[0][j], bs1 + bOff[j]);
        issue((t + STAGES - 1) % STAGES, kb0 + (t + STAGES - 1) * BK);
        cp_async_commit();

        // k step 1: 16 mma per warp cover the barrier, the prefetch and the refill above
#pragma unroll
        for (int i = 0; i < MF; ++i)
#pragma unroll
            for (int j = 0; j < NG; ++j) {
                mma16816(acc[i][2 * j], af[i], bf[1][j][0], bf[1][j][1]);
                mma16816(acc[i][2 * j + 1], af[i], bf[1][j][2], bf[1][j][3]);
            }

        // the next tile's A fragments are already in registers, so the loop back edge
        // only has to issue the 16 step-0 mma.
    }

    // peeled last k tile: same compute, no producer work
    {
        constexpr int t = KTILES - 1;
        const int stage = t % STAGES;
        const __half* as = smem + stage * ASZ;
        const __half* bs = smem + STAGES * ASZ + stage * BSZ;
#pragma unroll
        for (int i = 0; i < MF; ++i)
#pragma unroll
            for (int j = 0; j < NG; ++j) {
                mma16816(acc[i][2 * j], af[i], bf[0][j][0], bf[0][j][1]);
                mma16816(acc[i][2 * j + 1], af[i], bf[0][j][2], bf[0][j][3]);
            }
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
