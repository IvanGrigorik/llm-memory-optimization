// FP16 x FP16 -> FP32 GEMM for one fixed shape: 128x128x32 tile, 4-stage cp.async pipeline, split-K=2.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;             // the only shape this kernel must handle
constexpr int BM = 128, BN = 128, BK = 32;                // 8 x 8 x 2 = 128 blocks, no M/N/K tail
constexpr int THREADS = 512;                              // 16 warps, warp grid 4x4, warp tile 32x32
constexpr int SPLITK = 2;
constexpr int KSPLIT = K / SPLITK;                        // 131072
constexpr int STAGES = 4;
constexpr int LDA = BK + 8, LDB = BN + 8;                 // 40 / 136 halves: ideal ldmatrix wavefronts
constexpr int A_TILE = BM * LDA, B_TILE = BK * LDB;       // 5120 / 4352 halves
constexpr int SMEM_BYTES = STAGES * (A_TILE + B_TILE) * static_cast<int>(sizeof(__half));  // 75776 B
constexpr int KTILES = KSPLIT / BK;                       // 4096, exact
constexpr int CHUNKS = THREADS;                           // one 16-B chunk per thread for A and for B
static_assert(M % BM == 0 && N % BN == 0 && KSPLIT % BK == 0, "shape must be a multiple of the tile");
static_assert(BM * BK / 8 == CHUNKS && BK * BN / 8 == CHUNKS, "one chunk per thread per operand");
static_assert(SMEM_BYTES <= 101376, "shared memory per block limit");
static_assert(BM * BN * static_cast<int>(sizeof(float)) <= SMEM_BYTES, "epilogue tile must fit in the pipeline buffer");

__device__ __forceinline__ __half* stage_A(__half* smem, int s) { return smem + s * (A_TILE + B_TILE); }
__device__ __forceinline__ __half* stage_B(__half* smem, int s) { return stage_A(smem, s) + A_TILE; }

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N2>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N2)); }

// One 16-byte coalesced async copy per thread per operand: A is 128x32 halves, B is 32x128 halves.
__device__ __forceinline__ void load_stage(__half* smem, const __half* __restrict__ A, const __half* __restrict__ B,
                                           int bm, int bn, int tid, int s, int k0) {
    __half* a = stage_A(smem, s);
    __half* b = stage_B(smem, s);
    const int c = tid;
    const int ra = c >> 2, qa = (c & 3) << 3;   // 4 chunks of 8 halves per A row
    cp16(a + ra * LDA + qa, A + static_cast<std::size_t>(bm + ra) * K + k0 + qa);
    const int rb = c >> 4, qb = (c & 15) << 3;  // 16 chunks of 8 halves per B row
    cp16(b + rb * LDB + qb, B + static_cast<std::size_t>(k0 + rb) * N + bn + qb);
}

template <typename AccT, typename AFrag, typename BFrag>
__device__ __forceinline__ void compute_stage(const __half* sa, const __half* sb, int wm, int wn, AFrag (&a)[2],
                                             BFrag (&b)[2], AccT (&acc)[2][2]) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
#pragma unroll
        for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], sa + (wm * 32 + i * 16) * LDA + kk, LDA);
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], sb + kk * LDB + (wn * 32 + j * 16), LDB);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
}
}  // namespace gemm_baseline

// C[M,N] = A[M,K] * B[K,N], all row-major. C is zeroed by the launcher; both split-K blocks add their tile.
__global__ void __launch_bounds__(512) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                   float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) __half smem[];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;                 // 4x4 warp grid
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const int kbase = blockIdx.z * KSPLIT;                   // this block's split-K range

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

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

    // epilogue: split-K reduction through the now-dead pipeline buffer (no DRAM partials, no second kernel)
    cp_wait<0>();
    __syncthreads();
    float (*Csh)[BN] = reinterpret_cast<float (*)[BN]>(smem);  // 65536 B <= 75776 B
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&Csh[wm * 32 + i * 16][wn * 32 + j * 16], acc[i][j], BN, wmma::mem_row_major);
    __syncthreads();
    // consecutive threads -> consecutive floats: coalesced global RED.ADD.F32
#pragma unroll
    for (int i = 0; i < BM * BN / THREADS; ++i) {
        const int e = tid + i * THREADS, r = e >> 7, c = e & 127;
        atomicAdd(&C[static_cast<std::size_t>(bm + r) * N + bn + c], Csh[r][c]);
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
