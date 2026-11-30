// FP16 x FP16 -> FP32 GEMM for one fixed shape. Round 7 structure kept byte-for-byte (tile 128x256x64,
// 2 stages load-before-compute, chunk-major A with ldm 16, padded B with LDB 264, 512 threads, split-K 4,
// hoisted 6-register copy addressing, epilogue in the dead buffer + atomicAdd).  Two fixes this round:
//  (1) the B fragment set shrinks from bf[4] to bf[2] with two column passes per kk step, so the fragment
//      set drops 96 -> 88 registers and the hoisted fragment/copy bases stop spilling to local memory;
//  (2) the A cp.async units are remapped so each warp writes one contiguous 512-B run of shared memory
//      (was 16 isolated 32-B pieces, 4x excess shared wavefronts).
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

// A shared index: ((col>>4)*BM + row)*16 + (col&15)  (chunk-major, ldm = 16).
// A copy unit: u = tid + i*THREADS -> chunk u>>8, row (u>>1)&127, half u&1 (8 halves = 16 B).
// Unit i = 1 is exactly chunk+2 of the same row: shared +2*BM*16 halves, global +32 halves.
constexpr int A_UNIT_H = 32;                               // global halves between this thread's 2 A units
constexpr int A_UNIT2_B = 2 * BM * 16 * static_cast<int>(sizeof(__half));   // 8192 B shared between them
constexpr int B_UNIT_H = 16 * LDB;                         // shared halves between this thread's 4 B units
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

// Per-thread copy state: one shared byte address per operand (the other units are constant immediates)
// and one advancing global pointer per operand.
struct Pipe {
    const __half* Ap;   // A + (bm+arow)*K + kbase + chunk*16 + ahalf*8, advanced by BK per tile
    const __half* Bp;   // B + (kbase+rb)*N + bn + qb,                  advanced by BK*N per tile
    unsigned a_sh, b_sh;
};

// 6 fully coalesced 16-B copies into stage ST: 2 for A (k chunks 0..3 of the same row), 4 for B.
template <int ST>
__device__ __forceinline__ void load_tile(Pipe& p) {
    constexpr unsigned BASE = static_cast<unsigned>(ST * STAGE_B);
    constexpr unsigned AU = static_cast<unsigned>(A_UNIT2_B);
    constexpr unsigned BU = static_cast<unsigned>(B_UNIT_H * 2);
    constexpr unsigned BB = BASE + static_cast<unsigned>(A_BYTES);
    cp16o<BASE>(p.a_sh, p.Ap);                      // lanes 0..31 -> rows 0..15 of one chunk: 512 B
    cp16o<BASE + AU>(p.a_sh, p.Ap + A_UNIT_H);      // chunk+2, same row
    cp16o<BB>(p.b_sh, p.Bp);
    cp16o<BB + BU>(p.b_sh, p.Bp + B_ROWSKIP);
    cp16o<BB + 2 * BU>(p.b_sh, p.Bp + 2 * B_ROWSKIP);
    cp16o<BB + 3 * BU>(p.b_sh, p.Bp + 3 * B_ROWSKIP);
    p.Ap += BK;
    p.Bp += BKN;
}

// One k-tile of 64 in 4 kk steps of 16, each step in two 32-column passes.  a[2] (16 regs) is loaded once
// per kk step and reused by both passes; bf[2] (8 regs) is refilled per pass; acc[2][4] = 64 regs.
// Fragment set 88 registers, 6 ldmatrix + 8 mma per kk step.
template <int CUR, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void compute_stage(const __half* aw, const __half* bw, AFrag (&a)[2],
                                             BFrag (&bf)[2], AccT (&acc)[2][4]) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
    const __half* sa = aw + CUR * STAGE_H;                 // A chunk 0, row wm*32 (chunk-major, ldm = 16)
    const __half* sb = bw + CUR * STAGE_H + A_TILE;        // B column wn*64

#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {                  // kk is a compile-time immediate after unrolling
        wmma::load_matrix_sync(a[0], sa + (kk >> 4) * A_CHUNK_H, 16);
        wmma::load_matrix_sync(a[1], sa + (kk >> 4) * A_CHUNK_H + 256, 16);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {             // columns wn*64 + pass*32 + {0,16}
            const int col = pass * 32;
            wmma::load_matrix_sync(bf[0], sb + kk * LDB + col, LDB);
            wmma::load_matrix_sync(bf[1], sb + kk * LDB + col + 16, LDB);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::mma_sync(acc[0][pass * 2 + j], a[0], bf[j], acc[0][pass * 2 + j]);
                wmma::mma_sync(acc[1][pass * 2 + j], a[1], bf[j], acc[1][pass * 2 + j]);
            }
        }
    }
}

// One k-tile: wait for this thread's copies of tile kt, barrier (all warps' copies visible, and all
// warps done with the stage we are about to refill), issue tile kt+1 *before* the compute, commit.
template <int CUR, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void k_iter(Pipe& p, const __half* aw, const __half* bw, AFrag (&a)[2],
                                       BFrag (&bf)[2], AccT (&acc)[2][4], bool do_load) {
    cp_wait<0>();
    __syncthreads();
    if (do_load) load_tile<(CUR + 1) % STAGES>(p);          // uniform predicate
    cp_commit();                                           // always, empty group at the tail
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
    const int arow = (tid >> 1) & 127;                       // A row covered by both of this thread's units
    const int chunk = tid >> 8;                              // k chunk of unit 0 (0/1); unit 1 is chunk+2
    const int ahalf = tid & 1;                               // which 8-half half of the 16-wide chunk
    const int rb = tid >> 5, qb = (tid & 31) << 3;           // B unit tid: row rb, col qb (8 halves)
    const unsigned sbase = static_cast<unsigned>(__cvta_generic_to_shared(smem));

    Pipe p;
    p.a_sh = sbase + static_cast<unsigned>(((chunk * BM + arow) * 16 + ahalf * 8) *
                                           static_cast<int>(sizeof(__half)));
    p.b_sh = sbase + static_cast<unsigned>((rb * LDB + qb) * static_cast<int>(sizeof(__half)));
    p.Ap = A + static_cast<std::size_t>(bm + arow) * K + kbase + chunk * 16 + ahalf * 8;
    // B row must include this block's split-K offset (kbase).
    p.Bp = B + static_cast<std::size_t>(kbase + rb) * N + bn + qb;

    const __half* aw = smem + wm * 512;                      // warp's A rows (32 rows x 16-half chunks)
    const __half* bw = smem + wn * 64;                       // warp's B columns

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];      // single buffered
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];     // refilled per pass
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
