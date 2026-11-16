// FP16 x FP16 -> FP32 GEMM specialized to M=N=32768, K=256.
// vs round 1: conflict-free A cp.async chunk mapping, epilogue staging stride 16
// (conflict-free float4 read/write), double-buffered pipelined epilogue with
// streaming C stores, and an 8x8 block swizzle that keeps A/B resident in L2.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 32768, N = 32768, K = 256;               // the only shape this kernel must handle
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;                               // 8 warps in a 4x2 layout
constexpr int WARP_M = 4, WARP_N = 2;
constexpr int WM = BM / WARP_M, WN = BN / WARP_N;          // 32 x 64 outputs per warp
constexpr int MF = WM / 16, NF = WN / 16;                  // 2 x 4 wmma fragments
constexpr int KSTEPS = K / BK;                             // 8 pipelined stages
constexpr int LDA = BK + 8, LDB = BN + 8;                  // row padding -> conflict-free ldmatrix
constexpr int EPI_STRIDE = 16;                             // 16 floats = 16 banks -> float4 hits 32 banks
constexpr int EPI_WARPS = WARP_M * WARP_N;
constexpr int EPI_FLOATS = EPI_WARPS * 2 * 16 * EPI_STRIDE;  // two staging buffers per warp
constexpr int SWZ = 8;                                     // blocks per swizzle side
constexpr int NB_M = M / BM, NB_N = N / BN;
static_assert(M % BM == 0 && N % BN == 0, "shape must be a multiple of the tile");
static_assert(NB_M % SWZ == 0 && NB_N % SWZ == 0, "grid must divide the swizzle");
}  // namespace gemm_baseline

// 16 B global -> shared copy that does not block the issuing warp.
__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" : : : "memory"); }
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" : : "n"(NG) : "memory"); }

// Streaming 16 B store: C is written once, so keep it out of the way of A/B in L2.
__device__ __forceinline__ void st_cs_16(float* p, const float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 : : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

namespace gemm_baseline {
// The pipeline stages are dead by the time C is written, so the epilogue reuses them.
union SharedStorage {
    struct {
        __half A[2][BM][LDA];
        __half B[2][BK][LDB];
    } pipe;
    float epi[EPI_FLOATS];
};

// Coalesced 16 B copies of the A (BM x BK) and B (BK x BN) tiles into one stage.
__device__ __forceinline__ void load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                           __half (*As)[LDA], __half (*Bs)[LDB], int bm, int bn, int k0,
                                           int warp, int lane) {
    // A has 512 chunks of 16 B (two per thread). The 8 lanes of a wavefront take
    // rows 4 apart, so the 20-bank row stride spreads them over all 32 banks.
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r = it * 64 + warp * 8 + (lane >> 3) + (((lane >> 2) & 1) << 2);
        const int c = (lane & 3) * 8;
        cp_async_16(&As[r][c], A + static_cast<size_t>(bm + r) * K + k0 + c);
    }
    // B: 16 chunks per row, so one wavefront stays inside one row (already conflict free).
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int e = it * THREADS + warp * 32 + lane;
        const int r = e / (BN / 8), c = (e % (BN / 8)) * 8;
        cp_async_16(&Bs[r][c], B + static_cast<size_t>(k0 + r) * N + bn + c);
    }
}
}  // namespace gemm_baseline

// Each block computes a 128x128 tile of C with 8 warps (4x2), warp tile 32x64.
// Two cp.async stages overlap the global->shared traffic with the mma work; the
// shared rows are padded so ldmatrix hits 32 different banks; C is written from
// two per-warp staging tiles (stride 16, conflict free) with streaming stores.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    __shared__ __align__(16) SharedStorage smem;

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

    load_stage(A, B, smem.pipe.A[0], smem.pipe.B[0], bm, bn, 0, warp, lane);
    cp_commit();

    #pragma unroll
    for (int kb = 0; kb < KSTEPS; ++kb) {
        const int s = kb & 1;
        if (kb + 1 < KSTEPS) {
            load_stage(A, B, smem.pipe.A[s ^ 1], smem.pipe.B[s ^ 1], bm, bn, (kb + 1) * BK, warp, lane);
            cp_commit();
            cp_wait<1>();   // current stage has landed, the next one stays in flight
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            #pragma unroll
            for (int i = 0; i < MF; ++i)
                wmma::load_matrix_sync(af[i], &smem.pipe.A[s][wm * WM + i * 16][kk], LDA);
            #pragma unroll
            for (int j = 0; j < NF; ++j)
                wmma::load_matrix_sync(bf[j], &smem.pipe.B[s][kk][wn * WN + j * 16], LDB);
            #pragma unroll
            for (int i = 0; i < MF; ++i)
                #pragma unroll
                for (int j = 0; j < NF; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }

    // Epilogue: fragment idx+1 is staged while fragment idx is flushed to C, so the
    // shared round trip of one fragment is no longer on the critical path.
    float* eb[2];
    eb[0] = smem.epi + (warp * 2 + 0) * (16 * EPI_STRIDE);
    eb[1] = smem.epi + (warp * 2 + 1) * (16 * EPI_STRIDE);

    wmma::store_matrix_sync(eb[0], acc[0][0], EPI_STRIDE, wmma::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int idx = 0; idx < MF * NF; ++idx) {
        const int i = idx / NF, j = idx % NF;
        if (idx + 1 < MF * NF) {
            const int ni = (idx + 1) / NF, nj = (idx + 1) % NF;
            wmma::store_matrix_sync(eb[(idx + 1) & 1], acc[ni][nj], EPI_STRIDE, wmma::mem_row_major);
        }
        const int r0 = bm + wm * WM + i * 16, c0 = bn + wn * WN + j * 16;
        const float* src = eb[idx & 1];
        #pragma unroll
        for (int p = lane; p < 64; p += 32) {
            const int rr = p >> 2, cc = (p & 3) * 4;
            const float4 v = *reinterpret_cast<const float4*>(src + rr * EPI_STRIDE + cc);
            st_cs_16(C + static_cast<size_t>(r0 + rr) * N + c0 + cc, v);
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    const dim3 grid(gemm_baseline::N / gemm_baseline::BN, gemm_baseline::M / gemm_baseline::BM);
    gemm_kernel<<<grid, gemm_baseline::THREADS, 0, stream>>>(A, B, C);
}
