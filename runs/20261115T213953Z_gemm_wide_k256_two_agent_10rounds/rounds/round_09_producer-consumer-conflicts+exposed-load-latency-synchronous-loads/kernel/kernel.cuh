// FP16 x FP16 -> FP32 GEMM specialized to M=N=32768, K=256.
// vs round 7: the epilogue (which carries almost all of the runtime, because C is 4 GiB of
// streaming stores) is now double buffered and split into four 16x32-float slots per warp.
// Producer-consumer: the store_matrix_sync that produces a slot alternates between two
// 16x40-float buffers, so it no longer waits on the st.global.cs of the previous slot - the
// shared producer and the global consumer streams stay overlapped, and only one __syncwarp
// per slot is needed instead of the serialising pair. Exposed load latency: the four
// independent LDS.128 of a slot are issued before its four st.global.cs, so the shared-read
// latency pipelines into the stores. Each store still writes four line-complete 128 B C
// segments (512 B per instruction) and the 40-float stride (8 banks per row) keeps both the
// STS and the LDS.128 wavefronts conflict free. Main loop, tile sizes, LDA=24 / LDB=136,
// 4-stage cp.async pipeline and the 8x8 block swizzle are round 7's.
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
constexpr int EPI_STRIDE = WN / 2 + 8;                     // 40 floats = 160 B -> 8 banks per row
constexpr int EPI_BUFS = 2;                                // one slot staged while the other drains
constexpr int EPI_WARPS = WARP_M * WARP_N;
constexpr int EPI_FLOATS = EPI_WARPS * EPI_BUFS * 16 * EPI_STRIDE;
constexpr int SWZ = 8;                                     // blocks per swizzle side
constexpr int NB_M = M / BM, NB_N = N / BN;
static_assert(M % BM == 0 && N % BN == 0, "shape must be a multiple of the tile");
static_assert(NB_M % SWZ == 0 && NB_N % SWZ == 0, "grid must divide the swizzle");
static_assert(LDA % 8 == 0 && LDB % 8 == 0, "ldmatrix rows must stay 16 B aligned");
static_assert(EPI_STRIDE % 32 == 8, "staging stride must shift each row by 8 banks");
static_assert(EPI_STRIDE % 4 == 0 && (EPI_STRIDE * 4) % 32 == 0, "wmma ldm / row alignment");
static_assert(8 * 16 == (WN / 2) * 4, "8 lanes x 16 B must cover one 32-float staged row");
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
// the tensor cores work; the prefetch for stage kb+3 is issued after this step's
// ldmatrix so the mma inputs are never queued behind it.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    __shared__ __align__(32) SharedStorage smem;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARP_N, wn = warp % WARP_N;

    // 8x8 block swizzle: 64 consecutive blocks share a 1 MiB A/B working set.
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

    // Epilogue: four slots of (16 rows x 32 floats), two fragments side by side per slot,
    // alternating between two staging buffers. The 40-float stride (8 banks per row) keeps
    // store_matrix_sync and the LDS.128 wavefronts conflict free; lanes 0-7, 8-15, 16-23 and
    // 24-31 read rows 4*it+0..3 of a slot, so one st.global.cs writes four line-complete
    // 128 B C segments (512 B) at 16 B per lane.
    float (*eb)[EPI_STRIDE] =
        reinterpret_cast<float (*)[EPI_STRIDE]>(smem.epi + warp * (EPI_BUFS * 16 * EPI_STRIDE));
    const int rl = lane >> 3;            // which of the four staged rows this lane writes
    const int pcol = (lane & 7) * 4;     // 16 B chunk inside the 32-float group

    #pragma unroll
    for (int sub = 0; sub < MF * (NF / 2); ++sub) {
        const int i = sub >> 1, j0 = sub & 1;
        float (*buf)[EPI_STRIDE] = eb + (sub & 1) * 16;
        wmma::store_matrix_sync(&buf[0][0],  acc[i][2 * j0],     EPI_STRIDE, wmma::mem_row_major);
        wmma::store_matrix_sync(&buf[0][16], acc[i][2 * j0 + 1], EPI_STRIDE, wmma::mem_row_major);
        __syncwarp();
        // All four shared reads are independent: issue them first so their latency
        // overlaps, then stream the four stores out of registers.
        float4 v[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it)
            v[it] = *reinterpret_cast<const float4*>(&buf[4 * it + rl][pcol]);
        const int r0 = bm + wm * WM + i * 16 + rl;
        const int c0 = bn + wn * WN + j0 * 32 + pcol;
        #pragma unroll
        for (int it = 0; it < 4; ++it)
            st_cs_16(C + static_cast<size_t>(r0 + 4 * it) * N + c0, v[it]);
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    const dim3 grid(gemm_baseline::N / gemm_baseline::BN, gemm_baseline::M / gemm_baseline::BM);
    gemm_kernel<<<grid, gemm_baseline::THREADS, 0, stream>>>(A, B, C);
}
