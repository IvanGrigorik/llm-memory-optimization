// FP16 x FP16 -> FP32 GEMM for one fixed shape. Same kernel as round 10 (tile 128x256x64, 2 stages
// load-before-compute, chunk-major A with ldm 16, padded B with LDB 264, 512 threads, split-K 4, same warp
// map, same fragment schedule), but the k-loop is peeled: the tile copy is a compile-time template parameter
// (DO_LOAD) and the last two k-tiles are computed without issuing a copy. The hot loop therefore has no
// `if (kt+1<KTILES)` guards, so ptxas stops re-deriving Ap/Bp and the block/thread setup every iteration.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;              // the only shape this kernel must handle
constexpr int BM = 128, BN = 256, BK = 64;                 // 4 x 8 x 4 = 128 blocks, no M/N/K tail
constexpr int THREADS = 512;                               // 16 warps, warp grid 4x4, warp tile 32x64
constexpr int SPLITK = 4;
constexpr int KSPLIT = K / SPLITK;                         // 65536
constexpr int STAGES = 2;                                  // refill the stage the previous tile used
constexpr int LDB = BN + 8;                                // 264 halves, B only (A is unpadded)
constexpr int A_TILE = BM * BK;                            // 8192 halves, chunk-major
constexpr int B_TILE = BK * LDB;                           // 16896 halves
constexpr int STAGE_H = A_TILE + B_TILE;                   // 25088 halves per stage
constexpr int STAGE_B = STAGE_H * static_cast<int>(sizeof(__half));   // 50176 B
constexpr int A_BYTES = A_TILE * static_cast<int>(sizeof(__half));    // 16384 B
constexpr int SMEM_BYTES = STAGES * STAGE_B;               // 100352 B <= 101376
constexpr int KTILES = KSPLIT / BK;                        // 1024, exact and even
constexpr int EH = 128;                                    // epilogue staging width (two passes)

// A shared index: ((col>>4)*BM + row)*16 + (col&15).  A copy unit: 8 halves; unit u -> row u>>3, col (u&7)<<3.
constexpr int A_UNIT_H = 1024;                             // shared halves between this thread's 2 A units (+64 rows)
constexpr int B_UNIT_H = 16 * LDB;                         // shared halves between this thread's 4 B units (+16 rows)
constexpr int A_ROWSKIP = 64 * K;                          // global halves for +64 A rows
constexpr int B_ROWSKIP = 16 * N;                          // global halves for +16 B rows
constexpr int A_CHUNK_H = BM * 16;                         // shared halves per 16-wide k chunk of A (2048)
constexpr std::size_t BKN = static_cast<std::size_t>(BK) * N;   // B advance per k-tile

static_assert(M % BM == 0 && N % BN == 0 && KSPLIT % BK == 0, "shape must be a multiple of the tile");
static_assert(BK == 64 && KTILES % 2 == 0 && KTILES >= 4, "the k-loop is unrolled by STAGES == 2");
static_assert(SMEM_BYTES <= 101376, "shared memory per block limit");
static_assert(BM * EH * static_cast<int>(sizeof(float)) <= SMEM_BYTES, "epilogue half-tile must fit");

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N2>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N2)); }

// cp.async with a compile-time shared-memory byte offset folded into the address immediate.
template <unsigned OFF>
__device__ __forceinline__ void cp16o(unsigned saddr, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0+%1],[%2],16;\n" ::"r"(saddr), "n"(OFF), "l"(src));
}

// One k-tile of 64 in 4 kk steps of 16.  a[2] single buffered (16 regs, loaded at the top of each kk step),
// bf[4] recycled (16 regs, refilled right after its last use so the next step's ldmatrix spread across the
// current step's 8 mma), acc[2][4] = 64 regs.  Schedule identical to round 7/10.
template <int CUR, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void compute_stage(const __half* aw, const __half* bw, AFrag (&a)[2],
                                             BFrag (&bf)[4], AccT (&acc)[2][4]) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
    const __half* const sa = aw + CUR * STAGE_H;           // A chunk 0, row wm*32 (chunk-major, ldm = 16)
    const __half* const sb = bw + CUR * STAGE_H + A_TILE;  // B column wn*64

    // preload B fragments for kk = 0
    wmma::load_matrix_sync(bf[0], sb, LDB);
    wmma::load_matrix_sync(bf[1], sb + 16, LDB);
    wmma::load_matrix_sync(bf[2], sb + 32, LDB);
    wmma::load_matrix_sync(bf[3], sb + 48, LDB);

#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {                  // kk is a compile-time immediate after unrolling
        wmma::load_matrix_sync(a[0], sa + (kk >> 4) * A_CHUNK_H, 16);
        wmma::load_matrix_sync(a[1], sa + (kk >> 4) * A_CHUNK_H + 256, 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::mma_sync(acc[0][j], a[0], bf[j], acc[0][j]);
            wmma::mma_sync(acc[1][j], a[1], bf[j], acc[1][j]);
            if (kk + 16 < BK)                              // compile-time true for kk = 0, 16, 32
                wmma::load_matrix_sync(bf[j], sb + (kk + 16) * LDB + j * 16, LDB);   // bf[j] dead here
        }
    }
}

// One k-tile: wait for this thread's copies, barrier (all warps' copies visible, and all warps done with the
// stage about to be refilled), issue the next tile *before* the compute, commit, compute.
// DO_LOAD is a template parameter, so `if (DO_LOAD)` is not a branch and the peeled tail issues no copy.
// Ap/Bp/asa/bsa are by-value scalars; the caller advances Ap/Bp, the stage offset stays an immediate.
template <int CUR, bool DO_LOAD, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void k_iter(const __half* __restrict__ Ap, const __half* __restrict__ Bp,
                                       unsigned asa, unsigned bsa, const __half* aw, const __half* bw,
                                       AFrag (&a)[2], BFrag (&bf)[4], AccT (&acc)[2][4]) {
    cp_wait<0>();
    __syncthreads();
    if (DO_LOAD) {
        constexpr unsigned LOAD_ST = static_cast<unsigned>((CUR + 1) % STAGES);   // the other stage
        constexpr unsigned BASE = LOAD_ST * static_cast<unsigned>(STAGE_B);
        constexpr unsigned AU = static_cast<unsigned>(A_UNIT_H * 2);
        constexpr unsigned BU = static_cast<unsigned>(B_UNIT_H * 2);
        constexpr unsigned BB = BASE + static_cast<unsigned>(A_BYTES);
        cp16o<BASE>(asa, Ap);                              // A rows ar, ar+64
        cp16o<BASE + AU>(asa, Ap + A_ROWSKIP);
        cp16o<BB>(bsa, Bp);                                // B rows rb, rb+16, rb+32, rb+48
        cp16o<BB + BU>(bsa, Bp + B_ROWSKIP);
        cp16o<BB + 2 * BU>(bsa, Bp + 2 * B_ROWSKIP);
        cp16o<BB + 3 * BU>(bsa, Bp + 3 * B_ROWSKIP);
        cp_commit();
    }
    compute_stage<CUR>(aw, bw, a, bf, acc);
}
}  // namespace gemm_baseline

// C[M,N] = A[M,K] * B[K,N], all row-major. C is zeroed by the launcher; the 4 split-K blocks add their tile.
__global__ void __launch_bounds__(512) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                   float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) __half smem[];

    // --- per-thread setup: computed exactly once, never re-derived in the k-loop -------------------
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;                 // 4x4 warp grid
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;    // blockIdx.x = N index (A rows shared)
    const int kbase = blockIdx.z * KSPLIT;                   // this block's split-K range

    const int ar = tid >> 3, ac = (tid & 7) << 3;            // A unit tid: row ar, col ac (8 halves)
    const int rb = tid >> 5, qb = (tid & 31) << 3;           // B unit tid: row rb, col qb (8 halves)
    const unsigned sbase = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const unsigned asa = sbase + static_cast<unsigned>((((ac >> 4) * BM + ar) * 16 + (ac & 15)) *
                                                       static_cast<int>(sizeof(__half)));
    const unsigned bsa = sbase + static_cast<unsigned>((rb * LDB + qb) * static_cast<int>(sizeof(__half)));
    const __half* Ap = A + static_cast<std::size_t>(bm + ar) * K + kbase + ac;
    // B row must include this block's split-K offset (kbase).
    const __half* Bp = B + static_cast<std::size_t>(kbase + rb) * N + bn + qb;

    const __half* const aw = smem + wm * 512;                // warp's A rows (32 rows x 16-half chunks)
    const __half* const bw = smem + wn * 64;                 // warp's B columns

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];      // single buffered
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[4];     // recycled per j
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: tile 0 in flight, one commit group, then the pointers move to tile 1
    {
        constexpr unsigned AU = static_cast<unsigned>(A_UNIT_H * 2);
        constexpr unsigned BU = static_cast<unsigned>(B_UNIT_H * 2);
        constexpr unsigned BB = static_cast<unsigned>(A_BYTES);
        cp16o<0>(asa, Ap);
        cp16o<AU>(asa, Ap + A_ROWSKIP);
        cp16o<BB>(bsa, Bp);
        cp16o<BB + BU>(bsa, Bp + B_ROWSKIP);
        cp16o<BB + 2 * BU>(bsa, Bp + 2 * B_ROWSKIP);
        cp16o<BB + 3 * BU>(bsa, Bp + 3 * B_ROWSKIP);
        cp_commit();
    }
    Ap += BK;
    Bp += BKN;

    // Hot loop: 2 tiles per trip, no guards at all.  Each k_iter<CUR> computes stage CUR and refills the
    // other stage from the tile its Ap/Bp points at.
#pragma unroll 1
    for (int kt = 0; kt < KTILES - 2; kt += 2) {
        k_iter<0, true>(Ap, Bp, asa, bsa, aw, bw, a, bf, acc);
        Ap += BK;
        Bp += BKN;
        k_iter<1, true>(Ap, Bp, asa, bsa, aw, bw, a, bf, acc);
        Ap += BK;
        Bp += BKN;
    }
    // Peeled tail.  The loop's last trip computed tile KTILES-3 and left tile KTILES-2 in stage 0, so the
    // first peeled iteration computes it and still issues the copy of the final tile KTILES-1; only the very
    // last iteration is compute-only (no tile exists beyond it, so nothing is read past the k-range).
    k_iter<0, true>(Ap, Bp, asa, bsa, aw, bw, a, bf, acc);   // tile KTILES-2, fills stage 1 with KTILES-1
    k_iter<1, false>(Ap, Bp, asa, bsa, aw, bw, a, bf, acc);  // tile KTILES-1, compute only

    // epilogue: split-K reduction through the now-dead pipeline buffer (no DRAM partials, no second kernel).
    // 128x256 floats = 128 KB does not fit, so stage 128 columns at a time (64 KB <= 100352 B).
    cp_wait<0>();
    __syncthreads();
    float (*Csh)[EH] = reinterpret_cast<float (*)[EH]>(smem);
#pragma unroll
    for (int h = 0; h < BN / EH; ++h) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = wn * 64 + j * 16;
                if (col >= h * EH && col < (h + 1) * EH)  // warp-uniform predicate
                    wmma::store_matrix_sync(&Csh[wm * 32 + i * 16][col - h * EH], acc[i][j], EH,
                                            wmma::mem_row_major);
            }
        __syncthreads();
        // consecutive threads -> consecutive floats: coalesced global RED.ADD.F32
#pragma unroll
        for (int e = tid; e < BM * EH; e += THREADS) {
            const int r = e >> 7, c = e & (EH - 1);
            atomicAdd(&C[static_cast<std::size_t>(bm + r) * N + bn + h * EH + c], Csh[r][c]);
        }
        __syncthreads();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    cudaMemsetAsync(C, 0, static_cast<std::size_t>(M) * N * sizeof(float), stream);  // same stream, every call
    const dim3 grid(N / BN, M / BM, SPLITK);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
