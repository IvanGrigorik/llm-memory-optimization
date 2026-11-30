// FP16 x FP16 -> FP32 GEMM for one fixed shape: 128x256x32 tile, 3-stage cp.async pipeline,
// split-K=4, warp tile 32x64. This round: software-pipelined ldmatrix fragments (A double buffered,
// B recycled), every k-loop address hoisted, and the k-loop unrolled by STAGES so the stage index
// is a compile-time immediate. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;             // the only shape this kernel must handle
constexpr int BM = 128, BN = 256, BK = 32;                // 4 x 8 x 4 = 128 blocks, no M/N/K tail
constexpr int THREADS = 512;                              // 16 warps, warp grid 4x4, warp tile 32x64
constexpr int SPLITK = 4;
constexpr int KSPLIT = K / SPLITK;                        // 65536
constexpr int STAGES = 3;
constexpr int LDA = BK + 8, LDB = BN + 8;                 // 40 / 264 halves: ideal ldmatrix wavefronts
constexpr int A_TILE = BM * LDA, B_TILE = BK * LDB;       // 5120 / 8448 halves
constexpr int STAGE_H = A_TILE + B_TILE;                  // halves per stage
constexpr int STAGE_B = STAGE_H * static_cast<int>(sizeof(__half));   // 27136 B per stage
constexpr int A_BYTES = A_TILE * static_cast<int>(sizeof(__half));    // 10240 B per stage
constexpr int SMEM_BYTES = STAGES * STAGE_B;              // 81408 B
constexpr int KTILES = KSPLIT / BK;                       // 2048, exact
constexpr int EH = 128;                                   // epilogue staging width (two passes)
constexpr std::size_t BKN = static_cast<std::size_t>(BK) * N;   // B advance per k-tile
static_assert(M % BM == 0 && N % BN == 0 && KSPLIT % BK == 0, "shape must be a multiple of the tile");
static_assert(BK == 32, "the inner fragment pipeline is written for BK == 32");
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

// Per-thread copy state, computed once before the k-loop: shared byte addresses (already include the
// smem base and this thread's chunk offset) and the three global pointers for the next tile.
struct Pipe {
    const __half* Ap;   // A + (bm+ra)*K + kbase + qa, advanced by BK per tile
    const __half* Bp0;  // B + rb*N + bn + qb,       advanced by BK*N per tile
    const __half* Bp1;  // B + (rb+16)*N + bn + qb,  advanced by BK*N per tile
    unsigned a_sh, b0_sh, b1_sh;
};

// One k-tile: wait + one barrier, software-pipelined ldmatrix/mma, refill the freed stage, commit.
template <int CUR, typename AccT, typename AFrag, typename BFrag>
__device__ __forceinline__ void step(Pipe& p, const __half* aw, const __half* bw, AFrag (&af)[2][2],
                                     BFrag (&bf)[4], AccT (&acc)[2][4], bool do_load) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
    cp_wait<STAGES - 2>();
    __syncthreads();

    const __half* sa = aw + CUR * STAGE_H;                  // &sA[(wm*32)*LDA]
    const __half* sb = bw + CUR * STAGE_H + A_TILE;         // &sB[wn*64]

    // fragments for kk = 0
    wmma::load_matrix_sync(af[0][0], sa, LDA);
    wmma::load_matrix_sync(af[0][1], sa + 16 * LDA, LDA);
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::load_matrix_sync(bf[j], sb + j * 16, LDB);

    // kk = 0: A prefetch for kk = 16 goes first; bf[j] is refilled right after its two mma are issued
    wmma::load_matrix_sync(af[1][0], sa + 16, LDA);
    wmma::load_matrix_sync(af[1][1], sa + 16 * LDA + 16, LDA);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::mma_sync(acc[0][j], af[0][0], bf[j], acc[0][j]);
        wmma::mma_sync(acc[1][j], af[0][1], bf[j], acc[1][j]);
        wmma::load_matrix_sync(bf[j], sb + 16 * LDB + j * 16, LDB);
    }
    // kk = 16, fragments already in registers
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::mma_sync(acc[0][j], af[1][0], bf[j], acc[0][j]);
        wmma::mma_sync(acc[1][j], af[1][1], bf[j], acc[1][j]);
    }

    if (do_load) {  // uniform across the block
        constexpr unsigned NEXT = static_cast<unsigned>((CUR + 2) % STAGES) * static_cast<unsigned>(STAGE_B);
        cp16o<NEXT>(p.a_sh, p.Ap);
        cp16o<NEXT + static_cast<unsigned>(A_BYTES)>(p.b0_sh, p.Bp0);
        cp16o<NEXT + static_cast<unsigned>(A_BYTES)>(p.b1_sh, p.Bp1);
        p.Ap += BK;
        p.Bp0 += BKN;
        p.Bp1 += BKN;
    }
    cp_commit();  // always, empty group at the tail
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

    // --- hoisted copy addresses (scalars only) -------------------------------------------------
    const int ra = tid >> 2, qa = (tid & 3) << 3;            // A chunk: one per thread
    const int rb = tid >> 5, qb = (tid & 31) << 3;           // B chunks: rb and rb+16, same qb
    const unsigned sbase = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const unsigned a_sh = sbase + static_cast<unsigned>((ra * LDA + qa) * static_cast<int>(sizeof(__half)));
    // NOTE: A_BYTES is folded into the cp.async immediate, not into these registers (avoids double counting).
    const unsigned b0_sh = sbase + static_cast<unsigned>((rb * LDB + qb) * static_cast<int>(sizeof(__half)));
    const unsigned b1_sh = sbase + static_cast<unsigned>(((rb + 16) * LDB + qb) * static_cast<int>(sizeof(__half)));
    const __half* A0 = A + static_cast<std::size_t>(bm + ra) * K + kbase + qa;
    // B row must include this block's split-K offset (kbase), like round 3's k0 = kbase + tile*BK.
    const __half* B00 = B + static_cast<std::size_t>(kbase + rb) * N + bn + qb;
    const __half* B10 = B + static_cast<std::size_t>(kbase + rb + 16) * N + bn + qb;

    const __half* aw = smem + wm * 32 * LDA;                 // warp's A rows
    const __half* bw = smem + wn * 64;                       // warp's B columns

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2][2];  // [buf][i]
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[4];     // recycled per j
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: stages 0 and 1 in flight, one commit group each
    cp16o<0>(a_sh, A0);
    cp16o<static_cast<unsigned>(A_BYTES)>(b0_sh, B00);
    cp16o<static_cast<unsigned>(A_BYTES)>(b1_sh, B10);
    cp_commit();
    cp16o<static_cast<unsigned>(STAGE_B)>(a_sh, A0 + BK);
    cp16o<static_cast<unsigned>(STAGE_B + A_BYTES)>(b0_sh, B00 + BKN);
    cp16o<static_cast<unsigned>(STAGE_B + A_BYTES)>(b1_sh, B10 + BKN);
    cp_commit();

    Pipe p;
    p.a_sh = a_sh;
    p.b0_sh = b0_sh;
    p.b1_sh = b1_sh;
    p.Ap = A0 + 2 * BK;
    p.Bp0 = B00 + 2 * BKN;
    p.Bp1 = B10 + 2 * BKN;

    // k-loop unrolled by STAGES: the stage index is compile-time, no cur/nxt select chains
    for (int kb = 0; kb < KTILES; kb += STAGES) {
        step<0>(p, aw, bw, af, bf, acc, kb + 2 < KTILES);
        if (kb + 1 < KTILES) step<1>(p, aw, bw, af, bf, acc, kb + 3 < KTILES);
        if (kb + 2 < KTILES) step<2>(p, aw, bw, af, bf, acc, kb + 4 < KTILES);
    }

    // epilogue: split-K reduction through the now-dead pipeline buffer (no DRAM partials, no second kernel).
    // 128x256 floats = 128 KB does not fit, so stage 128 columns at a time (64 KB <= 81408 B).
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
