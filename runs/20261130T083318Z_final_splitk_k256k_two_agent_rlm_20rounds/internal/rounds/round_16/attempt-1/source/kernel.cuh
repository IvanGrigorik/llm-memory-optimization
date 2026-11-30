// FP16 x FP16 -> FP32 GEMM for one fixed shape. Round 7's structure is kept byte for byte (tile 128x256,
// 512 threads, warp tile 32x64, chunk-major unpadded A with ldm 16, padded B with LDB 264, single-buffered
// a[] + recycled bf[], Pipe struct by reference, shared-memory split-K epilogue). Only the pipeline changed:
// BK 64 -> 32 with STAGES = 3, so the copies of the next two k-tiles stay in flight while one tile computes
// (2 groups pending, cp.async.wait_group 1), and each thread issues just 1 A + 2 B copy units per stage.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;              // the only shape this kernel must handle
constexpr int BM = 128, BN = 256, BK = 32;                 // 4 x 8 x 4 = 128 blocks, no M/N/K tail
constexpr int THREADS = 512;                               // 16 warps, warp grid 4x4, warp tile 32x64
constexpr int SPLITK = 4;
constexpr int KSPLIT = K / SPLITK;                         // 65536
constexpr int STAGES = 3;                                  // two groups in flight, refill tile kt-1's stage
constexpr int LDB = BN + 8;                                // 264 halves, B only (A is unpadded)
constexpr int A_TILE = BM * BK;                            // 4096 halves, chunk-major
constexpr int B_TILE = BK * LDB;                           // 8448 halves
constexpr int STAGE_H = A_TILE + B_TILE;                   // 12544 halves per stage
constexpr int STAGE_B = STAGE_H * static_cast<int>(sizeof(__half));   // 25088 B
constexpr int A_BYTES = A_TILE * static_cast<int>(sizeof(__half));    // 8192 B
constexpr int SMEM_BYTES = STAGES * STAGE_B;               // 75264 B <= 101376
constexpr int KTILES = KSPLIT / BK;                        // 2048, exact (2048 = 3*682 + 2)
constexpr int EH = 128;                                    // epilogue staging width (two passes)

// A shared index: ((col>>4)*BM + row)*16 + (col&15).  A copy unit: 8 halves; unit u -> row u>>2, col (u&3)<<3.
constexpr int B_UNIT_H = 16 * LDB;                         // shared halves between this thread's 2 B units
constexpr int B_ROWSKIP = 16 * N;                          // global halves for +16 B rows
constexpr int A_CHUNK_H = BM * 16;                         // shared halves per 16-wide k chunk of A (2048)
constexpr std::size_t BKN = static_cast<std::size_t>(BK) * N;   // B advance per k-tile

static_assert(M % BM == 0 && N % BN == 0 && KSPLIT % BK == 0, "shape must be a multiple of the tile");
static_assert(KTILES % STAGES == 2, "the k-loop is peeled for KTILES % 3 == 2");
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

// Per-thread copy state: one shared byte address per operand (the other unit is a constant immediate)
// and one advancing global pointer per operand.
struct Pipe {
    const __half* Ap;   // A + (bm+ar)*K + kbase + ac, advanced by BK per tile
    const __half* Bp;   // B + (kbase+rb)*N + bn + qb,   advanced by BK*N per tile
    unsigned a_sh, b_sh;
};

// 3 fully coalesced 16-B copies into stage ST: 1 for A (row ar), 2 for B (rows rb, rb+16).
template <int ST>
__device__ __forceinline__ void load_tile(Pipe& p) {
    constexpr unsigned BASE = static_cast<unsigned>(ST * STAGE_B);
    constexpr unsigned BU = static_cast<unsigned>(B_UNIT_H * 2);
    constexpr unsigned BB = BASE + static_cast<unsigned>(A_BYTES);
    cp16o<BASE>(p.a_sh, p.Ap);
    cp16o<BB>(p.b_sh, p.Bp);
    cp16o<BB + BU>(p.b_sh, p.Bp + B_ROWSKIP);
    p.Ap += BK;
    p.Bp += BKN;
}

// One k-tile of 32 in 2 kk steps of 16.  a[2] single buffered (16 regs, loaded at the top of each kk step),
// bf[4] recycled (16 regs, refilled right after its last use so the next step's ldmatrix spread across the
// current step's 8 mma), acc[2][4] = 64 regs.  96 fragment registers, no double buffering, no prefetch.
template <int CUR, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void compute_stage(const __half* aw, const __half* bw, AFrag (&a)[2],
                                             BFrag (&bf)[4], AccT (&acc)[2][4]) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
    const __half* sa = aw + CUR * STAGE_H;                 // A chunk 0, row wm*32 (chunk-major, ldm = 16)
    const __half* sb = bw + CUR * STAGE_H + A_TILE;        // B column wn*64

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
            if (kk + 16 < BK)                              // compile-time true only for kk = 0 at BK = 32
                wmma::load_matrix_sync(bf[j], sb + (kk + 16) * LDB + j * 16, LDB);   // bf[j] dead here
        }
    }
}

// One k-tile with compile-time stage CUR.  Wait until tile kt's copies are done (<= 1 group pending), barrier
// (also proves the stage we refill below is free), issue tile kt+2, commit, then compute.  DO_LOAD is false for
// the two peeled tail iterations, which have nothing left to load.
template <int CUR, bool DO_LOAD, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void k_step(Pipe& p, const __half* aw, const __half* bw, AFrag (&a)[2],
                                       BFrag (&bf)[4], AccT (&acc)[2][4]) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (DO_LOAD) load_tile<(CUR + STAGES - 1) % STAGES>(p);   // stage of tile kt-1, freed above
    cp_commit();                                              // always (empty group at the tail)
    compute_stage<CUR>(aw, bw, a, bf, acc);
}
}  // namespace gemm_baseline

// C[M,N] = A[M,K] * B[K,N], all row-major. C is zeroed by the launcher; the 4 split-K blocks add their tile.
__global__ void __launch_bounds__(512) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                   float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) __half smem[];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;                 // 4x4 warp grid
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;    // blockIdx.x = N index (A rows shared)
    const int kbase = blockIdx.z * KSPLIT;                   // this block's split-K range

    // --- hoisted copy addresses: one shared address and one global pointer per operand ----------
    const int ar = tid >> 2, ac = (tid & 3) << 3;            // A unit tid: row ar, col ac (8 halves)
    const int rb = tid >> 5, qb = (tid & 31) << 3;           // B unit tid: row rb, col qb (8 halves)
    const unsigned sbase = static_cast<unsigned>(__cvta_generic_to_shared(smem));

    Pipe p;
    p.a_sh = sbase + static_cast<unsigned>((((ac >> 4) * BM + ar) * 16 + (ac & 15)) *
                                           static_cast<int>(sizeof(__half)));
    p.b_sh = sbase + static_cast<unsigned>((rb * LDB + qb) * static_cast<int>(sizeof(__half)));
    p.Ap = A + static_cast<std::size_t>(bm + ar) * K + kbase + ac;
    // B row must include this block's split-K offset (kbase).
    p.Bp = B + static_cast<std::size_t>(kbase + rb) * N + bn + qb;

    const __half* aw = smem + wm * 512;                      // warp's A rows (32 rows x 16-half chunks)
    const __half* bw = smem + wn * 64;                       // warp's B columns

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];      // single buffered
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[4];     // recycled per j
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: tiles 0 and 1 in flight, one commit group each
    load_tile<0>(p);
    cp_commit();
    load_tile<1>(p);
    cp_commit();

    // 3 stages: tile kt lives in stage kt%3, tile kt+2 is loaded into (kt+2)%3 while kt computes.
    constexpr int NFULL = (KTILES / STAGES) * STAGES;        // 2046
    int kt = 0;
    for (; kt < NFULL; kt += STAGES) {
        k_step<0, true>(p, aw, bw, a, bf, acc);
        k_step<1, true>(p, aw, bw, a, bf, acc);
        k_step<2, true>(p, aw, bw, a, bf, acc);
    }
    k_step<0, false>(p, aw, bw, a, bf, acc);                 // tile 2046, nothing left to load
    k_step<1, false>(p, aw, bw, a, bf, acc);                 // tile 2047

    // epilogue: split-K reduction through the now-dead pipeline buffer (no DRAM partials, no second kernel).
    // 128x256 floats = 128 KB does not fit, so stage 128 columns at a time (64 KB <= 75264 B).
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
