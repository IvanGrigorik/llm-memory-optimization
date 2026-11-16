// FP16 x FP16 -> FP32 GEMM specialized to M=N=32768, K=256.
// vs round 3: (a) bank conflicts -- the epilogue stages each pair of 16x16 fragments
// side by side in a 16x40-float buffer (stride 40 floats = 8 banks/row) so the
// store_matrix_sync pair-stores hit all 32 banks and each flush instruction writes
// a full 128 B cache line per row (4 rows x 128 B = 512 B, all 32 banks); (b)
// producer-consumer -- the epilogue no longer aliases the pipeline stages, so the
// block-wide barrier before it is gone (only a __syncwarp is needed), the A/B
// tiles for the first stages of the NEXT output tile are issued before the
// current tile is flushed (cross-tile prefetch), the swizzle grows 8x8 -> 32x32
// to cut A/B DRAM re-reads ~4x and to make neighbouring blocks write adjacent
// 512 B strips, and the cp.async groups now hold two whole tile pairs.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 32768, N = 32768, K = 256;               // the only shape this kernel must handle
constexpr int BM = 128, BN = 128, BK = 16;
constexpr int THREADS = 256;                               // 8 warps in a 4x2 layout
constexpr int WARP_M = 4, WARP_N = 2;
constexpr int WM = BM / WARP_M, WN = BN / WARP_N;          // 32 x 64 outputs per warp
constexpr int MF = WM / 16, NF = WN / 16;                  // 2 x 4 wmma fragments
constexpr int KSTEPS = K / BK;                             // 16 pipelined steps
constexpr int STAGES = 4;                                  // 3 tiles always in flight
constexpr int LDA = BK + 8;                                // 48 B rows -> 12 banks, 8 rows hit all 32
constexpr int LDB = BN + 8;                                // 272 B rows -> 4 banks, 8 rows hit all 32
constexpr int EPI_STRIDE = 40;                             // 160 B rows -> 8 banks: 4 rows cover 32
constexpr int EPI_WARPS = WARP_M * WARP_N;
constexpr int EPI_FLOATS = EPI_WARPS * 2 * 16 * EPI_STRIDE;  // two pair buffers per warp
constexpr int SWZ = 32;                                    // blocks per swizzle side
constexpr int NB_M = M / BM, NB_N = N / BN;
static_assert(M % BM == 0 && N % BN == 0, "shape must be a multiple of the tile");
static_assert(NB_M % SWZ == 0 && NB_N % SWZ == 0, "grid must divide the swizzle");
static_assert(LDA % 8 == 0 && LDB % 8 == 0, "ldmatrix rows must stay 16 B aligned");
static_assert(NF % 2 == 0, "epilogue flushes fragment pairs");
static_assert(sizeof(float) * EPI_FLOATS <= STAGES * (BM * LDA + BK * LDB) * sizeof(__half),
              "epilogue must not grow the union");
}  // namespace gemm_baseline

// 16 B global -> shared copy that does not block the issuing warp.
__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" : : : "memory"); }
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" : : "n"(NG) : "memory"); }
// Number of groups that may stay in flight; folded to a constant when the loop unrolls.
__device__ __forceinline__ void cp_wait_dyn(int n) {
    if (n <= 0) cp_wait<0>();
    else if (n == 1) cp_wait<1>();
    else cp_wait<2>();
}

// Streaming 16 B store: C is written once, so keep it out of the way of A/B in L2.
__device__ __forceinline__ void st_cs_16(float* p, const float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 : : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

namespace gemm_baseline {
// The epilogue staging has its own memory now, so the pipeline stages stay live
// across the flush and the next tile's loads can be issued first.
union SharedStorage {
    struct {
        __half A[STAGES][BM][LDA];
        __half B[STAGES][BK][LDB];
    } pipe;
    float epi[EPI_FLOATS];
};
static_assert(sizeof(SharedStorage) <= 49152, "must stay under the static smem cap");

// One 16 B chunk per thread for both tiles. A rows inside a wavefront are 2 apart
// (the 48 B row stride then spreads the 8 lanes over all 32 banks); B stays inside
// one row so each wavefront is 128 B contiguous in global and in shared.
__device__ __forceinline__ void load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                           __half (*As)[LDA], __half (*Bs)[LDB], int bm, int bn, int k0,
                                           int warp, int lane) {
    const int p = lane >> 3, lq = lane & 7;
    {
        const int r = warp * 16 + (p >> 1) * 8 + (p & 1) + ((lq >> 1) << 1);
        const int c = (lq & 1) * 8;
        cp_async_16(&As[r][c], A + static_cast<size_t>(bm + r) * K + k0 + c);
    }
    {
        const int r = warp * 2 + (lane >> 4);
        const int c = (lane & 15) * 8;
        cp_async_16(&Bs[r][c], B + static_cast<size_t>(k0 + r) * N + bn + c);
    }
}
}  // namespace gemm_baseline

// Each block computes a 128x128 tile of C with 8 warps (4x2), warp tile 32x64.
// Four cp.async stages keep three tiles of global->shared traffic in flight while
// the tensor cores work, and one barrier per K step suffices because the load for
// stage kb+3 is issued after the barrier that retired stage kb-1.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    __shared__ __align__(16) SharedStorage smem;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARP_N, wn = warp % WARP_N;
    const int p = lane >> 3, lq = lane & 7;

    // 32x32 block swizzle: the 4 MiB A/B slab of a super-block stays in L2 and the
    // 32 blocks of a super-block row write adjacent 512 B strips of the same C rows.
    const int bid = blockIdx.x + blockIdx.y * gridDim.x;
    const int sup = bid / (SWZ * SWZ), inner = bid % (SWZ * SWZ);
    const int spn = NB_N / SWZ;
    const int bm = (sup / spn * SWZ + inner / SWZ) * BM;
    const int bn = (sup % spn * SWZ + inner % SWZ) * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[MF];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[NF];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MF][NF];
    #pragma unroll
    for (int i = 0; i < MF; ++i)
        #pragma unroll
        for (int j = 0; j < NF; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(A, B, smem.pipe.A[s], smem.pipe.B[s], bm, bn, s * BK, warp, lane);
        cp_commit();
    }

    #pragma unroll
    for (int kb = 0; kb < KSTEPS; ++kb) {
        const int s = kb & (STAGES - 1);
        const int nx = (kb + STAGES - 1) & (STAGES - 1);
        const int rest = KSTEPS - 1 - kb;                 // groups that may stay in flight
        cp_wait_dyn(rest < (STAGES - 2) ? rest : (STAGES - 2));
        __syncthreads();         // stage kb published, stage kb-1 fully consumed
        if (kb + STAGES - 1 < KSTEPS) {
            load_stage(A, B, smem.pipe.A[nx], smem.pipe.B[nx], bm, bn,
                       (kb + STAGES - 1) * BK, warp, lane);
            cp_commit();
        }
        #pragma unroll
        for (int i = 0; i < MF; ++i)
            wmma::load_matrix_sync(af[i], &smem.pipe.A[s][wm * WM + i * 16][0], LDA);
        #pragma unroll
        for (int j = 0; j < NF; ++j)
            wmma::load_matrix_sync(bf[j], &smem.pipe.B[s][0][wn * WN + j * 16], LDB);
        #pragma unroll
        for (int i = 0; i < MF; ++i)
            #pragma unroll
            for (int j = 0; j < NF; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    // No block-wide barrier here: the staging buffer no longer aliases the stages,
    // and every warp only ever reads fragments it staged itself.

    // Epilogue: fragment pairs (i, 2j), (i, 2j+1) are staged side by side in a
    // 16 x 40 buffer and flushed as 4 x (4 rows x 128 B) full-line stores. Pair
    // idx+1 is staged while pair idx is flushed, and the loads for the next output
    // tile's first stages go out before the flush so the DRAM keeps streaming.
    float* eb[2];
    eb[0] = smem.epi + (warp * 2 + 0) * (16 * EPI_STRIDE);
    eb[1] = smem.epi + (warp * 2 + 1) * (16 * EPI_STRIDE);

    wmma::store_matrix_sync(eb[0], acc[0][0], EPI_STRIDE, wmma::mem_row_major);
    wmma::store_matrix_sync(eb[0] + 16, acc[0][1], EPI_STRIDE, wmma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int idx = 0; idx < MF * NF / 2; ++idx) {
        const int i = idx / (NF / 2), jp = idx % (NF / 2);
        if (idx + 1 < MF * NF / 2) {
            const int ni = (idx + 1) / (NF / 2), njp = (idx + 1) % (NF / 2);
            float* nxt = eb[(idx + 1) & 1];
            wmma::store_matrix_sync(nxt, acc[ni][2 * njp], EPI_STRIDE, wmma::mem_row_major);
            wmma::store_matrix_sync(nxt + 16, acc[ni][2 * njp + 1], EPI_STRIDE, wmma::mem_row_major);
        }
        const int r0 = bm + wm * WM + i * 16, c0 = bn + wn * WN + jp * 32;
        const float* src = eb[idx & 1];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int rr = it * 4 + p;
            const int cc = lq * 4;
            const float4 v = *reinterpret_cast<const float4*>(src + rr * EPI_STRIDE + cc);
            st_cs_16(C + static_cast<size_t>(r0 + rr) * N + c0 + cc, v);
        }
        __syncwarp();
    }

    // Cross-tile prefetch: retire the pipeline and start the next block's first
    // stages before the current block's stores have drained.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(A, B, smem.pipe.A[s], smem.pipe.B[s], bm, bn, s * BK, warp, lane);
        cp_commit();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    const dim3 grid(gemm_baseline::N / gemm_baseline::BN, gemm_baseline::M / gemm_baseline::BM);
    gemm_kernel<<<grid, gemm_baseline::THREADS, 0, stream>>>(A, B, C);
}
