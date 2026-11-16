// Round 8 rewrite of round 4.  Same 128x256x32 tile, 16 warps, 4-stage cp.async pipeline
// and the same XOR-swizzled ldmatrix layout, but the work split is balanced: the grid is
// one block per SM (nblocks, 142 instead of 128) and each block owns a contiguous slice of
// the flattened (output tile, k tile) space, so no SM idles.  A slice spans at most two
// 128x256 output tiles, each flushed with red.global.add.f32 from the accumulators.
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
constexpr int NTN = N / BN;                     // 4 output tiles along n
constexpr int NTM = M / BM;                     // 8 output tiles along m
constexpr int NTILES = NTM * NTN;               // 32 output tiles
constexpr int KTOT = K / BK;                    // 8192 k tiles per output tile
constexpr int WORK = NTILES * KTOT;             // 262144 work units (< 2^31)
constexpr int STAGES = 4;                       // cp.async pipeline depth
constexpr int AROW = BK;                        // 32 halves (64 B) per A row
constexpr int BROW = BN;                        // 256 halves (512 B) per B row
constexpr int ASZ = BM * AROW;                  // 4096 halves = 8 KB
constexpr int BSZ = BK * BROW;                  // 8192 halves = 16 KB
constexpr int SMEM_HALVES = STAGES * (ASZ + BSZ);
constexpr int SMEM_BYTES = SMEM_HALVES * static_cast<int>(sizeof(__half));
constexpr int A_ROW_STEP = 16 * AROW * 2;       // 1024 B: A fragment i=1
constexpr int B_K_STEP = 16 * BROW * 2;         // 8192 B: B k step 1
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape/tile mismatch");
static_assert(NTN == 4, "tile index mapping");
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

// C[M,N] = A[M,K] * B[K,N], row-major.  The (output tile, k tile) space is cut into
// nblocks contiguous slices, one per SM; each slice is walked tile by tile and every
// finished tile is flushed with FP32 global reductions (C is zeroed by the launcher).
__global__ void __launch_bounds__(gemm_cfg::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
            int nblocks) {
    using namespace gemm_cfg;
    if (nblocks < 1) return;

    extern __shared__ char smem_raw[];
    __half* smem = reinterpret_cast<__half*>((reinterpret_cast<std::uintptr_t>(smem_raw) + 15u) &
                                             ~static_cast<std::uintptr_t>(15u));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    // ---- cp.async coordinates (independent of the output tile) ----------------
    // A tile: 128 rows x 4 chunks of 8 halves -> 512 chunks, one per thread.
    const int a_row = tid >> 2;
    const int a_ch = tid & 3;
    const int a_soff = a_row * AROW + ((a_ch ^ ((a_row >> 1) & 3)) << 3);
    // B tile: 32 rows x 32 chunks -> 1024 chunks, two per thread.
    const int b_row = tid >> 5;
    const int b_ch = tid & 31;
    const int b_soff0 = b_row * BROW + ((b_ch ^ (b_row & 7)) << 3);

    // ---- swizzled ldmatrix addresses (constant per lane) ----------------------
    const int lrow = (lane & 7) + (((lane >> 3) & 1) << 3);   // 0..15 inside a 16-row block
    const int hi = lane >> 4;                                 // 0/1: 16-B chunk offset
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

    // ---- this block's slice of the flattened work space (plain int math) ------
    const int w0 = blockIdx.x * WORK / nblocks;
    const int w1 = (blockIdx.x + 1) * WORK / nblocks;

    int w = w0;
    for (int seg = 0; seg < 4 && w < w1; ++seg) {
        const int tile = w / KTOT;
        if (tile >= NTILES) break;
        const int kt0 = w - tile * KTOT;                  // first k tile of this slice
        int wend = (tile + 1) * KTOT;
        if (wend > w1) wend = w1;
        const int nseg = wend - tile * KTOT;              // k tiles in this slice
        w = wend;
        const int kh = kt0 * BK;                          // half offset (multiple of BK)

        const int bm = (tile / NTN) * BM;
        const int bn = (tile % NTN) * BN;

        const __half* a_gptr = A + static_cast<size_t>(bm + a_row) * K + a_ch * 8;
        const __half* b_gptr0 = B + bn + static_cast<size_t>(b_row) * N + b_ch * 8;
        const __half* b_gptr1 = b_gptr0 + static_cast<size_t>(16) * N;

        uint32_t af[MF][4];
        uint32_t bf[2][NG][4];          // [0] = step 0 / next tile, [1] = step 1
        float acc[MF][NF][4];
#pragma unroll
        for (int i = 0; i < MF; ++i)
#pragma unroll
            for (int j = 0; j < NF; ++j)
#pragma unroll
                for (int d = 0; d < 4; ++d) acc[i][j][d] = 0.0f;

        // prologue: only the stages this slice needs, so no cp.async runs past its end
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < nseg) {
                __half* as = smem + s * ASZ;
                __half* bs = smem + STAGES * ASZ + s * BSZ;
                const size_t kb = static_cast<size_t>(kh + s * BK);
                const size_t kbB = kb * N;
                cp_async16(as + a_soff, a_gptr + kb);
                cp_async16(bs + b_soff0, b_gptr0 + kbB);
                cp_async16(bs + b_soff0 + 16 * BROW, b_gptr1 + kbB);
            }
            cp_async_commit();
        }
        cp_async_wait<STAGES - 2>();   // first k tile resident, next two in flight
        __syncthreads();
        ldm_x4<0>(af[0], smem + aBase);
        ldm_x4<A_ROW_STEP>(af[1], smem + aBase);
#pragma unroll
        for (int j = 0; j < NG; ++j) ldm_x4t<0>(bf[0][j], smem + STAGES * ASZ + bOff[j]);

        for (int t = 0; t < nseg; ++t) {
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
#pragma unroll
            for (int i = 0; i < MF; ++i)
#pragma unroll
                for (int j = 0; j < NG; ++j) {
                    mma16816(acc[i][2 * j], af[i], bf[1][j][0], bf[1][j][1]);
                    mma16816(acc[i][2 * j + 1], af[i], bf[1][j][2], bf[1][j][3]);
                }

            // producer side at the tile boundary, behind the 16 queued step-1 mma:
            // wait for tile t+1, release the stage tile t+3 overwrites, refill it,
            // then prefetch tile t+1's step-0 fragments.
            if (t + 1 < nseg) {
                cp_async_wait<1>();        // tile t+1 resident, tile t+2 still in flight
                __syncthreads();
                const int ntl = t + STAGES - 1;
                if (ntl < nseg) {
                    const int ns = ntl % STAGES;
                    __half* as2 = smem + ns * ASZ;
                    __half* bs2 = smem + STAGES * ASZ + ns * BSZ;
                    const size_t kb = static_cast<size_t>(kh + ntl * BK);
                    const size_t kbB = kb * N;
                    cp_async16(as2 + a_soff, a_gptr + kb);
                    cp_async16(bs2 + b_soff0, b_gptr0 + kbB);
                    cp_async16(bs2 + b_soff0 + 16 * BROW, b_gptr1 + kbB);
                }
                cp_async_commit();
                const int ns1 = (t + 1) % STAGES;
                const __half* as1 = smem + ns1 * ASZ;
                const __half* bs1 = smem + STAGES * ASZ + ns1 * BSZ;
                ldm_x4<0>(af[0], as1 + aBase);
                ldm_x4<A_ROW_STEP>(af[1], as1 + aBase);
#pragma unroll
                for (int j = 0; j < NG; ++j) ldm_x4t<0>(bf[0][j], bs1 + bOff[j]);
            }
        }

        cp_async_wait<0>();
        __syncthreads();               // no warp reads smem any more before the next slice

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
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    static bool attr_set = false;
    static int nblocks = 0;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             SMEM_BYTES + 16);
        int sms = 0;
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) sms = 0;
        if (sms < 1) sms = 128;
        if (sms > WORK) sms = WORK;
        nblocks = sms;
        attr_set = true;
    }
    // every partial tile is combined with reductions, so C must start at zero
    cudaMemsetAsync(C, 0, static_cast<size_t>(M) * N * sizeof(float), stream);
    gemm_kernel<<<nblocks, THREADS, SMEM_BYTES + 16, stream>>>(A, B, C, nblocks);
}
