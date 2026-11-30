// FP16 x FP16 -> FP32 GEMM for one fixed shape. Round-13 structure kept (tile 128x256x64, STAGES=2
// load-before-compute, chunk-major A ldm 16, padded B LDB 264, 512 threads, warp tile 32x64, split-K 4,
// by-value copy state, select-clamped last trip). Only the fragment loads changed: wmma::load_matrix_sync is
// replaced by a hand-written ldmatrix that takes a *shared* address whose per-lane part is pre-scaled to bytes
// once per thread, so every stage / kk / j offset is a compile-time immediate. That removes the one address
// IMAD that round 13 emitted before each of the 24 ldmatrix per k-tile.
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
constexpr int A_CHUNK_B = A_CHUNK_H * 2;                   // 4096 B per 16-wide k chunk of A
constexpr int LDB_B = LDB * 2;                             // 528 B per B row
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
// All state arrives by value; nothing is mutated here, so nothing lives in local memory.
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

using AFragT = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major>;
using BFragT = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major>;
using AccFragT = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;

// ldmatrix on a shared address: the per-lane part is already in bytes and lives in one register, the
// stage / kk / j part is the immediate OFF, so each load is exactly one LDSM with [reg+imm].
template <unsigned OFF>
__device__ __forceinline__ void ldm_a(AFragT& f, unsigned addr) {
    unsigned* d = reinterpret_cast<unsigned*>(&f);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr), "n"(OFF));
}
template <unsigned OFF>
__device__ __forceinline__ void ldm_b(BFragT& f, unsigned addr) {
    unsigned* d = reinterpret_cast<unsigned*>(&f);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr), "n"(OFF));
}

// one column block of the warp tile: 2 mma, then bf[J] is dead and is refilled for kk+16 (compile-time bool).
template <int J, unsigned OFF, bool RELOAD>
__device__ __forceinline__ void step_j(unsigned bldm, AFragT (&a)[2], BFragT (&bf)[4], AccFragT (&acc)[2][4]) {
    using namespace nvcuda;
    wmma::mma_sync(acc[0][J], a[0], bf[J], acc[0][J]);
    wmma::mma_sync(acc[1][J], a[1], bf[J], acc[1][J]);
    if (RELOAD) ldm_b<OFF>(bf[J], bldm);
}

// One kk step of 16: 2 A ldmatrix, 8 mma, 4 B ldmatrix refills. All offsets are immediates.
template <int CUR, int KK>
__device__ __forceinline__ void kk_step(unsigned aldm, unsigned bldm, AFragT (&a)[2], BFragT (&bf)[4],
                                        AccFragT (&acc)[2][4]) {
    constexpr unsigned AOFF = static_cast<unsigned>(CUR * STAGE_B + (KK >> 4) * A_CHUNK_B);
    constexpr unsigned B0 = static_cast<unsigned>(CUR * STAGE_B + A_BYTES + (KK + 16) * LDB_B);
    constexpr bool RELOAD = (KK + 16 < BK);
    ldm_a<AOFF>(a[0], aldm);                       // rows wm*32 .. +15
    ldm_a<AOFF + 512u>(a[1], aldm);                // rows +16 .. +31
    step_j<0, B0 + 0u, RELOAD>(bldm, a, bf, acc);
    step_j<1, B0 + 32u, RELOAD>(bldm, a, bf, acc);
    step_j<2, B0 + 64u, RELOAD>(bldm, a, bf, acc);
    step_j<3, B0 + 96u, RELOAD>(bldm, a, bf, acc);
}

// One k-tile of 64: a[2] single buffered (16 regs), bf[4] recycled (16 regs), acc[2][4] = 64 regs.
template <int CUR>
__device__ __forceinline__ void compute_stage(unsigned aldm, unsigned bldm, AFragT (&a)[2], BFragT (&bf)[4],
                                             AccFragT (&acc)[2][4]) {
    constexpr unsigned B0 = static_cast<unsigned>(CUR * STAGE_B + A_BYTES);
    ldm_b<B0>(bf[0], bldm);                        // B fragments for kk = 0
    ldm_b<B0 + 32u>(bf[1], bldm);
    ldm_b<B0 + 64u>(bf[2], bldm);
    ldm_b<B0 + 96u>(bf[3], bldm);
    kk_step<CUR, 0>(aldm, bldm, a, bf, acc);
    kk_step<CUR, 16>(aldm, bldm, a, bf, acc);
    kk_step<CUR, 32>(aldm, bldm, a, bf, acc);
    kk_step<CUR, 48>(aldm, bldm, a, bf, acc);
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

    // --- ldmatrix bases: shared byte address of this warp's A / B tile, per-lane part already in bytes ---
    const int lane = tid & 31;
    const unsigned aldm = sbase + static_cast<unsigned>(wm * 1024) +
                          static_cast<unsigned>((lane & 15) * 32 + (lane >> 4) * 16);
    const unsigned bldm = sbase + static_cast<unsigned>(wn * 128) +
                          static_cast<unsigned>((lane & 15) * LDB_B + (lane >> 4) * 16);

    AFragT a[2];                                             // single buffered
    BFragT bf[4];                                            // recycled per j
    AccFragT acc[2][4];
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
        compute_stage<0>(aldm, bldm, a, bf, acc);                    // tile kt   <- stage 0
        Ap += BK;
        Bp += BKN;
        cp_wait<0>();
        __syncthreads();
        load_tile<0>(asa, bsa, (kt + 2 < KTILES) ? Ap : Ap - BK,
                               (kt + 2 < KTILES) ? Bp : Bp - BKN);   // stage 0 <- tile kt+2
        cp_commit();
        compute_stage<1>(aldm, bldm, a, bf, acc);                    // tile kt+1 <- stage 1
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
