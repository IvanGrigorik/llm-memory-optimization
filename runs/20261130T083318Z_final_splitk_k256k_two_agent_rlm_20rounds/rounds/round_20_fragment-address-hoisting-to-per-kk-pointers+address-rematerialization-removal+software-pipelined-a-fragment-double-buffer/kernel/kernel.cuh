// FP16 x FP16 -> FP32 GEMM for one fixed shape.  Round 19 kept byte-for-byte except the fragment
// addressing inside compute_stage (tile 128x256x64, STAGES=2 load-before-compute, chunk-major A ldm 16,
// padded B LDB 264, 512 threads, warp tile 32x64, split-K 4, by-value copy state, guard-free k-loop).
// Round 19 spent ~2.2 instructions per ldmatrix because the six fragment addresses were expressions in
// kk.  Now compute_stage keeps two running pointers advanced once per kk step (sak += 2048 halves for A,
// sbk += 16*LDB = 4224 halves for B, i.e. 16 k-rows), so all six loads are <pointer> + literal
// (A: 0/256/+2048/+2304, B: 0/16/32/48/+4224/+4240) and the ldmatrix address is a register plus an
// immediate.  Schedule, mma/refill interleaving, registers (a 16 + bf 8 +
// acc 64 = 88 fragment regs) and everything else are round 19's.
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
static_assert(BK == 64 && KTILES % 2 == 0, "the k-loop is unrolled by STAGES == 2");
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

// 6 fully coalesced 16-B copies into stage ST: 2 for A (rows ar, ar+64), 4 for B (rows rb..rb+48).
// Two shared byte addresses (A chunk-major, B row-major, so their per-thread offsets differ); A_BYTES and
// the unit strides are compile-time immediates. All state arrives by value and nothing is mutated here.
template <int ST>
__device__ __forceinline__ void load_tile(unsigned asa, unsigned bsa, const __half* Ap, const __half* Bp) {
    constexpr unsigned BASE = static_cast<unsigned>(ST * STAGE_B);
    constexpr unsigned AU = static_cast<unsigned>(A_UNIT_H * 2);
    constexpr unsigned BU = static_cast<unsigned>(B_UNIT_H * 2);
    constexpr unsigned BB = BASE + static_cast<unsigned>(A_BYTES);
    cp16o<BASE>(asa, Ap);
    cp16o<BASE + AU>(asa, Ap + A_ROWSKIP);
    cp16o<BB>(bsa, Bp);
    cp16o<BB + BU>(bsa, Bp + B_ROWSKIP);
    cp16o<BB + 2 * BU>(bsa, Bp + 2 * B_ROWSKIP);
    cp16o<BB + 3 * BU>(bsa, Bp + 3 * B_ROWSKIP);
}

// One k-tile of 64 in 4 kk steps of 16.  a is single buffered (8 regs, reloaded for the second 16-row
// block), bf[4] recycled (16 regs, refilled right after its last use so the next step's ldmatrix spread
// across the current step's 8 mma), acc[2][4] = 64 regs: 88 fragment registers.  The two generic bases
// aw/bw arrive as plain pointers formed once from smem, so every fragment load is base + immediate.
template <int CUR, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void compute_stage(const __half* aw, const __half* bw, AFrag (&a)[2],
                                              BFrag (&bf)[2], AccT (&acc)[2][4]) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
    // Two running pointers advanced once per kk step (2 adds per step): every one of the six fragment
    // loads below is now <pointer> + literal, so the per-lane ldmatrix address collapses to one
    // register + immediate instead of an expression in kk.
    constexpr int BKK = 16 * LDB;                          // B halves per kk step: 16 k-rows (4224)
    const __half* sak = aw + CUR * STAGE_H;                // A chunk 0, row wm*32 (chunk-major, ldm = 16)
    const __half* sbk = bw + CUR * STAGE_H + A_TILE;       // B column wn*64

    // preload for kk = 0: bf[0] <- c0, a[0] <- rows 0..15, a[1] <- rows 16..31, bf[1] <- c1
    wmma::load_matrix_sync(bf[0], sbk, LDB);
    wmma::load_matrix_sync(a[0], sak, 16);
    wmma::load_matrix_sync(a[1], sak + 256, 16);
    wmma::load_matrix_sync(bf[1], sbk + 16, LDB);

    // Per kk step: 8 mma in the order (r0,c0) (r1,c0) (r0,c1) (r1,c1) (r0,c2) (r1,c2) (r0,c3) (r1,c3),
    // round 19's exact interleaving: each a-slot is refilled right after its own last use, each bf slot
    // right after its own last use.  Fragment registers unchanged: a 16 + bf 8 + acc 64 = 88.
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
        wmma::mma_sync(acc[0][0], a[0], bf[0], acc[0][0]);
        wmma::mma_sync(acc[1][0], a[1], bf[0], acc[1][0]);           // bf[0] dead
        wmma::load_matrix_sync(bf[0], sbk + 32, LDB);                // c2 of this kk step
        wmma::mma_sync(acc[0][1], a[0], bf[1], acc[0][1]);
        wmma::mma_sync(acc[1][1], a[1], bf[1], acc[1][1]);           // bf[1] dead
        wmma::load_matrix_sync(bf[1], sbk + 48, LDB);                // c3 of this kk step
        wmma::mma_sync(acc[0][2], a[0], bf[0], acc[0][2]);
        wmma::mma_sync(acc[1][2], a[1], bf[0], acc[1][2]);           // bf[0] dead
        if (kk + 16 < BK) wmma::load_matrix_sync(bf[0], sbk + BKK, LDB);   // next step's c0
        wmma::mma_sync(acc[0][3], a[0], bf[1], acc[0][3]);           // a[0] dead here (WAR reuse)
        if (kk + 16 < BK) wmma::load_matrix_sync(a[0], sak + A_CHUNK_H, 16);
        wmma::mma_sync(acc[1][3], a[1], bf[1], acc[1][3]);           // a[1], bf[1] dead here
        if (kk + 16 < BK) {
            wmma::load_matrix_sync(a[1], sak + A_CHUNK_H + 256, 16);
            wmma::load_matrix_sync(bf[1], sbk + BKK + 16, LDB);      // next step's c1
        }
        sak += A_CHUNK_H;                                            // one add per kk step (2048 halves)
        sbk += BKK;                                                  // one add per kk step (16 rows = 16*LDB)
    }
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

    // --- copy state: 2 shared byte addresses + 2 advancing global pointers, all plain scalars ----------
    const int ar = tid >> 3, ac = (tid & 7) << 3;            // A unit tid: row ar, col ac (8 halves)
    const int rb = tid >> 5, qb = (tid & 31) << 3;           // B unit tid: row rb, col qb (8 halves)
    const unsigned sbase = static_cast<unsigned>(__cvta_generic_to_shared(smem));

    const unsigned asa = sbase + static_cast<unsigned>((((ac >> 4) * BM + ar) * 16 + (ac & 15)) *
                                                       static_cast<int>(sizeof(__half)));
    const unsigned bsa = sbase + static_cast<unsigned>((rb * LDB + qb) * static_cast<int>(sizeof(__half)));
    const __half* Ap = A + static_cast<std::size_t>(bm + ar) * K + kbase + ac;
    // B row must include this block's split-K offset (kbase).
    const __half* Bp = B + static_cast<std::size_t>(kbase + rb) * N + bn + qb;

    const __half* aw = smem + wm * 512;                      // warp's A rows (32 rows x 16-half chunks)
    const __half* bw = smem + wn * 64;                       // warp's B columns

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];      // rows 0-15 / 16-31
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];     // c0,c2 / c1,c3
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: tile 0 in flight (stage 0), one commit group; Ap/Bp then point at tile 1
    load_tile<0>(asa, bsa, Ap, Bp);
    cp_commit();
    Ap += BK;
    Bp += BKN;

    // 2 stages, no guards: tile kt comes from stage kt&1, the refill target is the stage freed by the
    // barrier above. On the last trip the select clamps the pointer so the redundant copy re-reads the
    // block's own last tile into the stage that was just consumed (in range, same block k-range).
    for (int kt = 0; kt < KTILES; kt += 2) {
        cp_wait<0>();
        __syncthreads();
        load_tile<1>(asa, bsa, (kt + 1 < KTILES) ? Ap : Ap - BK,
                          (kt + 1 < KTILES) ? Bp : Bp - BKN);   // stage 1 <- tile kt+1
        cp_commit();
        compute_stage<0>(aw, bw, a, bf, acc);                   // tile kt   <- stage 0
        Ap += BK;
        Bp += BKN;
        cp_wait<0>();
        __syncthreads();
        load_tile<0>(asa, bsa, (kt + 2 < KTILES) ? Ap : Ap - BK,
                          (kt + 2 < KTILES) ? Bp : Bp - BKN);   // stage 0 <- tile kt+2
        cp_commit();
        compute_stage<1>(aw, bw, a, bf, acc);                   // tile kt+1 <- stage 1
        Ap += BK;
        Bp += BKN;
    }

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
