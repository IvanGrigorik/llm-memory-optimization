// FP16 x FP16 -> FP32 GEMM specialized to M=N=32768, K=256.
// vs round 7: the epilogue now stages a FULL 128-float block-tile row per warp pair
// (warps wn=0 and wn=1 of the same wm share a 16x136-float buffer), so one
// st.global.cs.v4 per lane covers 512 B of a single C row: four complete, 512 B
// aligned lines per instruction instead of two 256 B segments 128 KiB apart
// (uncoalesced access). The 136-float (544 B = 8 banks) row stride keeps the
// store_matrix_sync STS conflict free and the 512 B flush read spans all 32 banks
// (bank conflicts). Main loop, tile sizes and the cp.async pipeline are round 7's.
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
constexpr int PAIRS = WARP_M;                              // one staging buffer per wm
constexpr int EPI_ROWS = 16;                               // rows of one fragment row
constexpr int EPI_STRIDE = BN + 8;                         // 136 floats = 544 B -> 8 banks per row
constexpr int EPI_FLOATS = PAIRS * EPI_ROWS * EPI_STRIDE;  // 34816 B, fits the pipeline union
constexpr int SWZ = 8;                                     // blocks per swizzle side
constexpr int NB_M = M / BM, NB_N = N / BN;
static_assert(M % BM == 0 && N % BN == 0, "shape must be a multiple of the tile");
static_assert(NB_M % SWZ == 0 && NB_N % SWZ == 0, "grid must divide the swizzle");
static_assert(LDA % 8 == 0 && LDB % 8 == 0, "ldmatrix rows must stay 16 B aligned");
static_assert(EPI_STRIDE % 32 == 8, "staging stride must shift each row by 8 banks");
static_assert(EPI_STRIDE % 4 == 0 && (EPI_STRIDE * 4) % 32 == 0, "wmma ldm / row alignment");
static_assert(EPI_STRIDE >= BN, "a staged row must hold the whole block-tile row");
static_assert(32 * 4 == BN, "32 lanes x 16 B must cover one staged C row");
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
// The pipeline stages are dead by the time C is written, so the epilogue reuses them.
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
// stage kb+3 is issued after the barrier that retired stage kb-1. The prefetch is
// placed after this step's ldmatrix so the mma inputs are never queued behind it.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    __shared__ __align__(32) SharedStorage smem;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARP_N, wn = warp % WARP_N;

    // 8x8 block swizzle: 64 consecutive blocks share a 1 MiB A/B working set,
    // so B is re-read out of L2 instead of DRAM for every block row.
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
        #pragma unroll
        for (int i = 0; i < MF; ++i)
            wmma::load_matrix_sync(af[i], &smem.pipe.A[s][wm * WM + i * 16][0], LDA);
        #pragma unroll
        for (int j = 0; j < NF; ++j)
            wmma::load_matrix_sync(bf[j], &smem.pipe.B[s][0][wn * WN + j * 16], LDB);
        if (kb + STAGES - 1 < KSTEPS) {                    // prefetch only after the mma inputs are read
            load_stage(A, B, smem.pipe.A[nx], smem.pipe.B[nx], bm, bn,
                       (kb + STAGES - 1) * BK, warp, lane);
            cp_commit();
        }
        #pragma unroll
        for (int i = 0; i < MF; ++i)
            #pragma unroll
            for (int j = 0; j < NF; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    __syncthreads();   // every warp left the pipeline buffers before they are reused

    // Epilogue: the two warps of a wm pair stage a whole 128-float block-tile row
    // (wn=0 fills cols 0-63, wn=1 cols 64-127) in a shared 16x136-float buffer, so a
    // single 16 B-per-lane store covers 512 B of one C row: four line-complete, 512 B
    // aligned lines. Stride 136 floats = 8 banks per row keeps store_matrix_sync
    // conflict free; the flush read is 512 B contiguous, i.e. all 32 banks.
    float (*pb)[EPI_STRIDE] =
        reinterpret_cast<float (*)[EPI_STRIDE]>(smem.epi + (warp >> 1) * (EPI_ROWS * EPI_STRIDE));
    const int pcol = lane * 4;           // 16 B chunk of the staged 128-float row
    const int frow = wn * 8;             // this warp flushes 8 of the 16 staged rows

    #pragma unroll
    for (int i = 0; i < MF; ++i) {
        #pragma unroll
        for (int j = 0; j < NF; ++j)
            wmma::store_matrix_sync(&pb[0][wn * WN + j * 16], acc[i][j], EPI_STRIDE, wmma::mem_row_major);
        __syncthreads();                 // both halves of the row are staged
        // All eight shared reads are independent: issue them first so their latency
        // overlaps, then stream the eight 512 B stores out of registers.
        float4 v[8];
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr)
            v[rr] = *reinterpret_cast<const float4*>(&pb[frow + rr][pcol]);
        __syncthreads();                 // every lane read the buffer before it is refilled
        const int r0 = bm + wm * WM + i * 16 + frow;
        const int c0 = bn + pcol;
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr)
            st_cs_16(C + static_cast<size_t>(r0 + rr) * N + c0, v[rr]);
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    const dim3 grid(gemm_baseline::N / gemm_baseline::BN, gemm_baseline::M / gemm_baseline::BM);
    gemm_kernel<<<grid, gemm_baseline::THREADS, 0, stream>>>(A, B, C);
}
