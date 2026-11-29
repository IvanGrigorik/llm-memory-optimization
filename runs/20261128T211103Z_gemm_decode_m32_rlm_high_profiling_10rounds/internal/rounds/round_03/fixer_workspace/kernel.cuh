
// FP16 x FP16 -> FP32 GEMM for the fixed decode shape M=32, N=28672, K=8192. Only file editable.
// Round 3, built on round 1 (4-stage cp.async pipeline, +8-half padded shared tiles, 16 B copies).
//  * Uncoalesced access: every global read is a 16 B cp.async.cg whose 32 lanes cover one
//    contiguous 512 B run (one whole B row; threads 0..127 likewise cover whole A rows), so each
//    instruction is 16 sectors at 100% bytes/sector. The C store writes 512 B runs of one row.
//  * Producer-consumer conflicts: BN grew 128 -> 256 at BK = 32, so a block moves twice the bytes
//    per pipeline stage and needs half as many barriers per byte of the B stream; the refill of
//    the stage freed by the barrier is issued before the MMA sequence, keeping 3 stages (57 KB) in
//    flight. C lives in registers (2x8 warp grid, 16x32 per warp, four n8 mma per k step) and each
//    sub-tile spills to shared as soon as it is final, so the epilogue needs two barriers and no
//    full-tile store_matrix_sync round trip.
//  * Bank conflicts: shared strides stay 16 B aligned and +8 halves padded (A_LD = 40, B_LD = 264):
//    conflict free for ldmatrix and for the cp.async stores; the accumulator store_matrix_sync that
//    cost 8 wavefronts is gone, replaced by float2 stores over 32 consecutive columns of one row.
// BM=32, BN=256, BK=32, STAGES=4, 16 warps, 112 blocks, 76 KB dynamic smem (1 block/SM).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel handles
constexpr int BM = 32;                      // all M rows live in a single block
constexpr int BN = 256;                     // C columns per block -> 112 blocks
constexpr int BK = 32;                      // k elements per pipeline stage
constexpr int STAGES = 4;
constexpr int NWARPS = 16;                  // 2 (m) x 8 (n), each warp owns 16x32 of C
constexpr int THREADS = NWARPS * 32;
constexpr int NT = 4;                       // n8 mma sub-tiles per warp (32 columns)
constexpr int PAD = 8;                      // half elements of row padding -> conflict-free ldmatrix
constexpr int A_LD = BK + PAD;              // 40 halves = 80 B (multiple of 16 B)
constexpr int B_LD = BN + PAD;              // 264 halves = 528 B (multiple of 16 B)
constexpr int C_LD = BN + 4;                // 260 floats = 1040 B: float4-aligned epilogue stride
constexpr int B_CHUNKS = BK * BN / 8;       // 16 B chunks per B stage
constexpr int A_CHUNKS = BM * BK / 8;       // 16 B chunks per A stage
constexpr int B_PER_THREAD = B_CHUNKS / THREADS;
constexpr int K_ITERS = K / BK;
constexpr int ROWS_PER_WARP = BM / (NWARPS / 2);  // epilogue rows per warp (2 warps per row set)
constexpr int SMEM_BYTES = STAGES * (BM * A_LD + BK * B_LD) * static_cast<int>(sizeof(__half));
static_assert(N % BN == 0 && K % BK == 0 && BM == M, "shape must match the tile");
static_assert(B_CHUNKS % THREADS == 0 && B_PER_THREAD >= 1 && A_CHUNKS <= THREADS, "chunk split");
static_assert(NWARPS == 16 && BN / 8 == 32 && NT * 8 == 32, "warp grid covers 32x256");
static_assert(BM % (NWARPS / 2) == 0 && (NWARPS / 2) * ROWS_PER_WARP == BM, "epilogue row split");
static_assert((A_LD * 2) % 16 == 0 && (B_LD * 2) % 16 == 0 && (C_LD & 3) == 0, "vector alignment");
static_assert(SMEM_BYTES <= 101376, "must fit the opt-in shared memory cap");

struct Pipeline {
    __half As[STAGES][BM][A_LD];
    __half Bs[STAGES][BK][B_LD];
};
union SharedStorage {
    Pipeline pipe;
    float Cs[BM][C_LD];  // epilogue staging, aliases the pipeline buffers
};

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int NG>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NG));
}

// Stage one k-tile of A (32 x BK) and B (BK x BN) with 16 B async copies. A warp's 32 lanes take
// one whole 512 B B row (two rows per warp and per pass), so each cp.async is a single 16-sector run.
__device__ __forceinline__ void load_stage(SharedStorage& sm, int stage, int k0, const __half* __restrict__ A,
                                          const __half* __restrict__ B, int bn, int tid) {
    constexpr int BC = BN / 8;  // 16 B chunks per B row
    constexpr int AC = BK / 8;  // 16 B chunks per A row
#pragma unroll
    for (int i = 0; i < B_PER_THREAD; ++i) {
        const int c = tid + i * THREADS;
        const int r = c / BC;
        const int cc = c - r * BC;
        cp_async16(&sm.pipe.Bs[stage][r][cc * 8], B + static_cast<std::size_t>(k0 + r) * N + bn + cc * 8);
    }
    if (tid < A_CHUNKS) {  // threads 0..127: one contiguous 512 B run of A per warp
        const int m = tid / AC;
        const int cc = tid - m * AC;
        cp_async16(&sm.pipe.As[stage][m][cc * 8], A + static_cast<std::size_t>(m) * K + k0 + cc * 8);
    }
}
}  // namespace gemm_opt

// C[M,N] = A[M,K] * B[K,N], all row-major.
__global__ void __launch_bounds__(gemm_opt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_opt;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SharedStorage& sm = *reinterpret_cast<SharedStorage*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 3;  // 0..1 -> C rows wm*16
    const int wn = warp & 7;   // 0..7  -> C cols wn*32
    const int bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[NT];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) wmma::fill_fragment(acc[j], 0.0f);

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {  // prologue: fill all but one stage
        load_stage(sm, s, s * BK, A, B, bn, tid);
        cp_commit();
    }

    int stage = 0;
    for (int kb = 0; kb < K_ITERS; ++kb) {
        cp_wait<STAGES - 2>();  // the oldest in-flight stage has landed
        __syncthreads();        // every warp is done reading the stage refilled below
        // Refill the just-freed buffer before computing so 3 tiles stay in flight.
        int pf = stage + (STAGES - 1);
        if (pf >= STAGES) pf -= STAGES;
        const int nk = kb + (STAGES - 1);
        if (nk < K_ITERS) load_stage(sm, pf, nk * BK, A, B, bn, tid);
        cp_commit();

#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            wmma::load_matrix_sync(fa, &sm.pipe.As[stage][wm * 16][ks * 16], A_LD);
#pragma unroll
            for (int j = 0; j < NT; ++j)
                wmma::load_matrix_sync(fb[j], &sm.pipe.Bs[stage][ks * 16][wn * 32 + j * 8], B_LD);
#pragma unroll
            for (int j = 0; j < NT; ++j) wmma::mma_sync(acc[j], fa, fb[j], acc[j]);
        }
        if (++stage == STAGES) stage = 0;
    }

    cp_wait<0>();     // drain the trailing (empty) groups
    __syncthreads();  // pipeline buffers are done; they are reused as the C staging tile
    // Spill this warp's 16x32 accumulators as soon as they are final: 8 B per lane, the 32 lanes
    // covering 32 consecutive columns of one C row (conflict-free float2 stores).
    const int r0 = lane >> 2;       // 0..7
    const int c2 = (lane & 3) * 2;  // 0, 2, 4, 6
    float* row0 = &sm.Cs[wm * 16 + r0][wn * 32 + c2];
    float* row1 = row0 + 8 * C_LD;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float2 v0, v1;
        v0.x = acc[j].x[0];
        v0.y = acc[j].x[1];
        v1.x = acc[j].x[2];
        v1.y = acc[j].x[3];
        *reinterpret_cast<float2*>(row0 + j * 8) = v0;
        *reinterpret_cast<float2*>(row1 + j * 8) = v1;
    }
    __syncthreads();
    // Global store: warp pair (warp>>1) owns 4 C rows; each warp writes half a row = 32 x float4.
    const int cf = (warp & 1) * 128 + lane * 4;
    const int base = warp >> 1;
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int row = base + (NWARPS / 2) * i;
        const float4 v = *reinterpret_cast<const float4*>(&sm.Cs[row][cf]);
        *reinterpret_cast<float4*>(&C[static_cast<std::size_t>(row) * N + bn + cf]) = v;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    static bool init = false;
    if (!init) {  // 76 KB of dynamic shared memory per block: request the opt-in carveout
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        init = true;
    }
    const dim3 grid(N / BN);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
