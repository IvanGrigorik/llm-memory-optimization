
// FP16 x FP16 -> FP32 GEMM for one fixed shape. Round 7's inner machinery is kept byte-for-byte (2 stages
// load-before-compute, chunk-major A with ldm 16, padded B, a[2] single buffered + bf[4] recycled, 6 ldmatrix
// + 8 mma per kk step, 32x64 warp tile). This round only shrinks the block to 128x128x32 with 256 threads and
// 33792 B of shared memory so that TWO blocks are resident per SM and one block's copy/barrier phase is
// covered by the other block's tensor work. Epilogue now stages 64 columns at a time (Csh is float[128][64]).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;              // the only shape this kernel must handle
constexpr int BM = 128, BN = 128, BK = 32;                 // 8 x 8 x 2 = 128 blocks, no M/N/K tail
constexpr int THREADS = 256;                               // 8 warps: wm = warp>>1 (4), wn = warp&1 (2)
constexpr int SPLITK = 2;
constexpr int KSPLIT = K / SPLITK;                         // 131072
constexpr int STAGES = 2;                                  // refill the stage the previous tile used
constexpr int LDB = BN + 8;                                // 136 halves, B only (A is unpadded)
constexpr int A_TILE = BM * BK;                            // 4096 halves, chunk-major
constexpr int B_TILE = BK * LDB;                           // 4352 halves
constexpr int STAGE_H = A_TILE + B_TILE;                   // 8448 halves per stage
constexpr int STAGE_B = STAGE_H * static_cast<int>(sizeof(__half));   // 16896 B
constexpr int A_BYTES = A_TILE * static_cast<int>(sizeof(__half));    // 8192 B
constexpr int SMEM_BYTES = STAGES * STAGE_B;               // 33792 B -> 2 blocks/SM
constexpr int KTILES = KSPLIT / BK;                        // 4096, exact and even
constexpr int EH = 64;                                     // epilogue staging width (two passes)

// A shared index: ((col>>4)*BM + row)*16 + (col&15).  A copy unit: 8 halves, 4 units per row of 32 halves.
constexpr int A_UNIT_H = 64 * 16;                          // shared halves between this thread's 2 A units (+64 rows)
constexpr int B_UNIT_H = 16 * LDB;                         // shared halves between this thread's 2 B units (+16 rows)
constexpr int A_ROWSKIP = 64 * K;                          // global halves for +64 A rows
constexpr int B_ROWSKIP = 16 * N;                          // global halves for +16 B rows
constexpr int A_CHUNK_H = BM * 16;                         // shared halves per 16-wide k chunk of A (2048)
constexpr std::size_t BKN = static_cast<std::size_t>(BK) * N;   // B advance per k-tile

static_assert(M % BM == 0 && N % BN == 0 && KSPLIT % BK == 0, "shape must be a multiple of the tile");
static_assert(KTILES % 2 == 0, "the k-loop is unrolled by STAGES == 2");
static_assert(SMEM_BYTES <= 49152, "shared memory per block limit");
static_assert(2 * SMEM_BYTES <= 102400, "two blocks must fit in the SM's shared memory");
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

// 4 fully coalesced 16-B copies into stage ST: 2 for A (rows ar, ar+64), 2 for B (rows rb, rb+16).
template <int ST>
__device__ __forceinline__ void load_tile(Pipe& p) {
    constexpr unsigned BASE = static_cast<unsigned>(ST * STAGE_B);
    constexpr unsigned AU = static_cast<unsigned>(A_UNIT_H * 2);   // 2048 B
    constexpr unsigned BU = static_cast<unsigned>(B_UNIT_H * 2);   // 4352 B
    constexpr unsigned BB = BASE + static_cast<unsigned>(A_BYTES);
    cp16o<BASE>(p.a_sh, p.Ap);
    cp16o<BASE + AU>(p.a_sh, p.Ap + A_ROWSKIP);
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
            if (kk + 16 < BK)                              // compile-time true for kk = 0 only
                wmma::load_matrix_sync(bf[j], sb + (kk + 16) * LDB + j * 16, LDB);   // bf[j] dead here
        }
    }
}

// One k-tile: wait for this thread's copies of tile kt, barrier (all warps' copies visible, and all
// warps done with the stage we are about to refill), issue tile kt+1 *before* the compute, commit.
template <int CUR, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void k_iter(Pipe& p, const __half* aw, const __half* bw, AFrag (&a)[2],
                                       BFrag (&bf)[4], AccT (&acc)[2][4], bool do_load) {
    cp_wait<0>();
    __syncthreads();
    if (do_load) load_tile<(CUR + 1) % STAGES>(p);          // uniform predicate
    cp_commit();                                           // always, empty group at the tail
    compute_stage<CUR>(aw, bw, a, bf, acc);
}
}  // namespace gemm_baseline

// C[M,N] = A[M,K] * B[K,N], all row-major. C is zeroed by the launcher; the 2 split-K blocks add their tile.
__global__ void __launch_bounds__(256, 2) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) __half smem[];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;                 // 4x2 warp grid, warp tile 32x64
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;    // blockIdx.x = N index (A rows shared)
    const int kbase = blockIdx.z * KSPLIT;                   // this block's split-K range

    // --- hoisted copy addresses: one shared address and one global pointer per operand ----------
    const int ar = tid >> 2, ac = (tid & 3) << 3;            // A unit tid: row ar, col ac (8 halves)
    const int rb = tid >> 4, qb = (tid & 15) << 3;           // B unit tid: row rb, col qb (8 halves)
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

    // prologue: tile 0 in flight, one commit group
    load_tile<0>(p);
    cp_commit();

    // 2 stages: the refill target is the stage of tile kt-1, freed by the barrier at the top.
    for (int kt = 0; kt < KTILES; kt += 2) {
        k_iter<0>(p, aw, bw, a, bf, acc, kt + 1 < KTILES);
        k_iter<1>(p, aw, bw, a, bf, acc, kt + 2 < KTILES);
    }

    // epilogue: split-K reduction through the now-dead pipeline buffer (no DRAM partials, no second kernel).
    // The 128x128 float tile (64 KB) no longer fits in the 33792 B buffer, so stage 64 columns at a time
    // (128x64 floats = 32768 B).  Warp wn owns exactly columns wn*64 .. wn*64+63.
    cp_wait<0>();
    __syncthreads();
    float (*Csh)[EH] = reinterpret_cast<float (*)[EH]>(smem);
#pragma unroll
    for (int h = 0; h < BN / EH; ++h) {
        if (wn == h)                                          // warp-uniform predicate
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    wmma::store_matrix_sync(&Csh[wm * 32 + i * 16][j * 16], acc[i][j], EH,
                                            wmma::mem_row_major);
        __syncthreads();
        // consecutive threads -> consecutive floats: coalesced global RED.ADD.F32
#pragma unroll
        for (int e = tid; e < BM * EH; e += THREADS) {
            const int r = e >> 6, c = e & (EH - 1);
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
