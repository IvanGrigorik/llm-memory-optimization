// FP16 x FP16 -> FP32 GEMM for one fixed shape: 128x256x32 tile, 3-stage cp.async pipeline,
// split-K=4, warp tile 32x64. Only this file is editable.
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
constexpr int SMEM_BYTES = STAGES * (A_TILE + B_TILE) * static_cast<int>(sizeof(__half));  // 81408 B
constexpr int KTILES = KSPLIT / BK;                       // 2048, exact
constexpr int A_CHUNKS = BM * BK / 8;                     // 512 -> one 16-B chunk per thread
constexpr int B_CHUNKS = BK * BN / 8;                     // 1024 -> two 16-B chunks per thread
constexpr int EH = 128;                                   // epilogue staging width (two passes)
static_assert(M % BM == 0 && N % BN == 0 && KSPLIT % BK == 0, "shape must be a multiple of the tile");
static_assert(A_CHUNKS == THREADS, "one A chunk per thread");
static_assert(B_CHUNKS == 2 * THREADS, "two B chunks per thread");
static_assert(SMEM_BYTES <= 101376, "shared memory per block limit");
static_assert(BM * EH * static_cast<int>(sizeof(float)) <= SMEM_BYTES, "epilogue half-tile must fit");

__device__ __forceinline__ __half* stage_A(__half* smem, int s) { return smem + s * (A_TILE + B_TILE); }
__device__ __forceinline__ __half* stage_B(__half* smem, int s) { return stage_A(smem, s) + A_TILE; }

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N2>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N2)); }

// Fully coalesced 16-byte async copies: A is 128x32 halves (1 chunk/thread), B is 32x256 halves (2 chunks/thread).
__device__ __forceinline__ void load_stage(__half* smem, const __half* __restrict__ A, const __half* __restrict__ B,
                                           int bm, int bn, int tid, int s, int k0) {
    __half* a = stage_A(smem, s);
    __half* b = stage_B(smem, s);
    const int ra = tid >> 2, qa = (tid & 3) << 3;  // 4 chunks of 8 halves per A row
    cp16(a + ra * LDA + qa, A + static_cast<std::size_t>(bm + ra) * K + k0 + qa);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * THREADS;
        const int rb = c >> 5, qb = (c & 31) << 3;  // 32 chunks of 8 halves per B row
        cp16(b + rb * LDB + qb, B + static_cast<std::size_t>(k0 + rb) * N + bn + qb);
    }
}

// Warp tile 32x64: 2 a-fragments, 4 b-fragments, 8 HMMA per 6 ldmatrix.
template <typename AccT, typename AFrag, typename BFrag>
__device__ __forceinline__ void compute_stage(const __half* sa, const __half* sb, int wm, int wn, AFrag (&a)[2],
                                              BFrag (&b)[4], AccT (&acc)[2][4]) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
#pragma unroll
        for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], sa + (wm * 32 + i * 16) * LDA + kk, LDA);
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::load_matrix_sync(b[j], sb + kk * LDB + (wn * 64 + j * 16), LDB);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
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

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: STAGES-1 groups in flight
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(smem, A, B, bm, bn, tid, s, kbase + s * BK);
        cp_commit();
    }

    int cur = 0, nxt = STAGES - 1;
    for (int kt = 0; kt < KTILES; ++kt) {
        cp_wait<STAGES - 2>();  // tile kt is complete, STAGES-2 groups still in flight
        __syncthreads();        // and the buffer we refill below is free
        compute_stage(stage_A(smem, cur), stage_B(smem, cur), wm, wn, a, b, acc);
        const int nt = kt + STAGES - 1;
        if (nt < KTILES) load_stage(smem, A, B, bm, bn, tid, nxt, kbase + nt * BK);  // uniform branch
        cp_commit();                                                                 // always (empty at the tail)
        cur = (cur + 1 == STAGES) ? 0 : cur + 1;
        nxt = (nxt + 1 == STAGES) ? 0 : nxt + 1;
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
