#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>

// Warp-specialized FP16 GEMM (M=32, N=28672, K=8192). Warp 8 is a producer that issues
// cp.async tiles into a 5-stage ring; warps 0-7 are consumers doing WMMA. Full/empty
// mbarriers (sm_80-compatible test_wait) replace block-wide __syncthreads in the k-loop.
namespace gemm_baseline {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int BN = 256, BK = 32, CONS_WARPS = 8, THREADS = 288, STAGES = 5;
constexpr int KT = K / BK;
constexpr int APAD = BK + 8, BPAD = BN + 8;  // +8 halves = 16 B row padding (conflict-free wmma reads)
constexpr int A_STAGE = M * APAD, B_STAGE = BK * BPAD;  // elements per stage
constexpr size_t TILE_BYTES = size_t(STAGES) * (A_STAGE + B_STAGE) * sizeof(__half);
constexpr size_t SMEM_BYTES = TILE_BYTES + size_t(2 * STAGES) * sizeof(unsigned long long);
static_assert(N % BN == 0 && K % BK == 0 && M == 32, "shape must match the tiles");
static_assert(SMEM_BYTES <= 101376, "smem exceeds opt-in limit");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
// Same copy with a 256-B L2 prefetch hint: B rows are 512 B contiguous, so this pulls
// the neighbouring sectors into L2 earlier and improves DRAM burst efficiency.
__device__ __forceinline__ void cp_async16_pf(void* smem, const void* gmem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void mbar_init(unsigned addr, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(addr), "r"(count));
}
// test_wait.parity is supported on sm_80+ (try_wait requires sm_90).
__device__ __forceinline__ void mbar_wait(unsigned addr, unsigned parity) {
    asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra LAB_WAIT;\n}\n" ::"r"(addr),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned addr) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
// Arrives on the mbarrier once this thread's previously issued cp.async ops have completed.
__device__ __forceinline__ void cp_async_mbar_arrive(unsigned addr) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(addr) : "memory");
}

// C[M,N] = A[M,K] * B[K,N], all row-major. Block b computes C[:, 256b : 256b+256].
// Warp w (w < 8) owns columns [32w, 32w+32) as two 16-wide fragments, for both 16-row halves of M.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 1) gemm_kernel(const __half* __restrict__ A,
                                                                       const __half* __restrict__ B,
                                                                       float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);  // [STAGES][M][APAD]
    __half* Bs = As + STAGES * A_STAGE;                // [STAGES][BK][BPAD]
    unsigned long long* bars = reinterpret_cast<unsigned long long*>(smem_raw + TILE_BYTES);
    const unsigned full_base = static_cast<unsigned>(__cvta_generic_to_shared(bars));
    const unsigned empty_base = full_base + STAGES * 8;

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int bn = blockIdx.x * BN;

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full_base + s * 8, 32);          // 32 producer lanes arrive via cp.async
            mbar_init(empty_base + s * 8, CONS_WARPS);  // one arrival per consumer warp
        }
    }
    __syncthreads();

    if (warp == CONS_WARPS) {
        // Producer warp: fill ring stages as they are released by consumers.
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % STAGES;
            mbar_wait(empty_base + s * 8, ((kt / STAGES) & 1) ^ 1);
            const int k0 = kt * BK;
            __half* As_s = As + s * A_STAGE;
            __half* Bs_s = Bs + s * B_STAGE;
#pragma unroll
            for (int i = 0; i < 4; ++i) {  // A: 32 rows x 4 chunks of 8 halves
                const int idx = lane + i * 32, ar = idx / 4, ac = (idx % 4) * 8;
                cp_async16(As_s + ar * APAD + ac, A + static_cast<std::size_t>(ar) * K + k0 + ac);
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) {  // B: 32 rows x 32 chunks of 8 halves
                const int r = i, c = lane * 8;
                cp_async16_pf(Bs_s + r * BPAD + c, B + static_cast<std::size_t>(k0 + r) * N + bn + c);
            }
            cp_async_mbar_arrive(full_base + s * 8);
        }
        return;
    }

    // Consumer warps.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    for (int kt = 0; kt < KT; ++kt) {
        const int s = kt % STAGES;
        mbar_wait(full_base + s * 8, (kt / STAGES) & 1);
        const __half* As_s = As + s * A_STAGE;
        const __half* Bs_s = Bs + s * B_STAGE;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As_s + i * 16 * APAD + kk, APAD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], Bs_s + kk * BPAD + warp * 32 + j * 16, BPAD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        // Release this stage back to the producer once all warp reads are done.
        __syncwarp();
        if (lane == 0) mbar_arrive(empty_base + s * 8);
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(C + static_cast<std::size_t>(i * 16) * N + bn + warp * 32 + j * 16, acc[i][j], N,
                                    wmma::mem_row_major);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN);
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_BYTES));
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
