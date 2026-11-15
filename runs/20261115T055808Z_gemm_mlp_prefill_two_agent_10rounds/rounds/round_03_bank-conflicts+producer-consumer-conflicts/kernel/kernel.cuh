// FP16 x FP16 -> FP32 tensor-core GEMM, fully specialized for M=8192, N=28672, K=8192.
// 128x256x32 CTA tile, 512 threads (2x8 warps, 64x32 per warp), 3-stage cp.async pipeline,
// 16B vectorized global->shared copies, conflict-free padded shared strides, ONE block
// barrier per k-step with the refill issued before compute, L2-friendly tile swizzle and a
// float4 epilogue staged through conflict-free shared memory.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 8192, N = 28672, K = 8192;

constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 512;
constexpr int NWARP = THREADS / 32;            // 16 warps
constexpr int WM = 2, WN = NWARP / WM;         // 2 x 8 warp grid
constexpr int WARP_M = BM / WM;                // 64 rows per warp
constexpr int WARP_N = BN / WN;                // 32 cols per warp
constexpr int MF = WARP_M / 16;                // 4 wmma fragments along m
constexpr int NF = WARP_N / 16;                // 2 wmma fragments along n
constexpr int STAGES = 3;                      // cp.async pipeline depth

// ldmatrix.x4 issues one phase of 8 rows of 16 B; the eight 4-bank groups are disjoint iff the
// row stride in 4-B words is 4 mod 8.  Both strides below satisfy that (20 and 132 words) and
// stay 16-B aligned, so cp.async 16-B stores and ldmatrix are legal and conflict free.
constexpr int AS_LD = BK + 8;                  // 40 halves  = 80 B  = 20 words, 20 % 8 == 4
constexpr int BS_LD = BN + 8;                  // 264 halves = 528 B = 132 words, 132 % 8 == 4
constexpr int AS_H = BM * AS_LD;
constexpr int BS_H = BK * BS_LD;
constexpr int STAGE_H = AS_H + BS_H;
constexpr int PIPE_BYTES = STAGES * STAGE_H * 2;

constexpr int EPI_LD = 44;                     // 44 words: rows step 12 banks -> conflict-free float4 reads
constexpr int EPI_BYTES = NWARP * 16 * EPI_LD * 4;

constexpr int SMEM_BYTES = (PIPE_BYTES > EPI_BYTES ? PIPE_BYTES : EPI_BYTES) + 32;

constexpr int NUM_M_TILES = M / BM;            // 64
constexpr int NUM_N_TILES = N / BN;            // 112
constexpr int GM = 16, GN = 4;                 // tile group sized for the 96 MB L2
constexpr int GRP_N = NUM_N_TILES / GN;        // 28
constexpr int BLOCKS_PER_GROUP = GM * GN;      // 64
constexpr int NUM_BLOCKS = NUM_M_TILES * NUM_N_TILES;
constexpr int NUM_K_STEPS = K / BK;            // 256
static_assert(NUM_M_TILES % GM == 0 && NUM_N_TILES % GN == 0, "group tiling");
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "fixed shape tiling");
static_assert(BK % 16 == 0 && WARP_M % 16 == 0 && WARP_N % 16 == 0, "fragment tiling");
static_assert(AS_LD % 8 == 0 && BS_LD % 8 == 0, "16B aligned shared rows");
static_assert((AS_LD / 2) % 8 == 4 && (BS_LD / 2) % 8 == 4, "ldmatrix bank-conflict-free strides");
static_assert(EPI_LD % 4 == 0 && (EPI_LD % 32) % 8 == 4, "conflict-free epilogue stride");
static_assert(SMEM_BYTES <= 101376, "fits the opt-in shared memory cap");
}  // namespace gemm_opt

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NG)); }

// Coalesced 16-byte-per-thread global -> shared copy of one A/B k-slice into a pipeline stage.
__device__ __forceinline__ void load_tile(const __half* __restrict__ A, const __half* __restrict__ B,
                                          char* stage, int bm, int bn, int k0, int tid) {
    using namespace gemm_opt;
    __half* As = reinterpret_cast<__half*>(stage);
    __half* Bs = As + AS_H;
    {
        const int r = tid >> 2;              // 0..127
        const int c = (tid & 3) << 3;        // 0,8,16,24
        cp_async16(As + r * AS_LD + c, A + static_cast<std::size_t>(bm + r) * K + (k0 + c));
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int e = tid + p * THREADS;
        const int r = e >> 5;                // 0..31
        const int c = (e & 31) << 3;         // 0..248
        cp_async16(Bs + r * BS_LD + c, B + static_cast<std::size_t>(k0 + r) * N + (bn + c));
    }
}

__global__ void __launch_bounds__(gemm_opt::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                                const __half* __restrict__ B,
                                                                float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_opt;
    extern __shared__ __align__(32) char smem_raw[];
    char* sbase = smem_raw;
    {
        const unsigned long long a = reinterpret_cast<unsigned long long>(sbase);
        if (a & 31ull) sbase += 32u - static_cast<unsigned>(a & 31ull);
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WN, wn = warp % WN;

    // Swizzle the block index into a GM x GN group of tiles so the group's A/B panels stay in L2.
    const int pid = blockIdx.x;
    const int gid = pid / BLOCKS_PER_GROUP;
    const int lin = pid - gid * BLOCKS_PER_GROUP;
    const int gm = gid / GRP_N, gn = gid - gm * GRP_N;
    const int tm = lin / GN, tn = lin - tm * GN;
    const int bm = (gm * GM + tm) * BM;
    const int bn = (gn * GN + tn) * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[MF];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[NF];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MF][NF];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < NF; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // Prologue: fill STAGES-1 pipeline buffers, then wait so stage 0 is complete.
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_tile(A, B, sbase + s * (STAGE_H * 2), bm, bn, s * BK, tid);
        cp_commit();
    }
    cp_wait<STAGES - 2>();
    __syncthreads();

    const int arow = wm * WARP_M;
    const int bcol = wn * WARP_N;

    // Steady state: exactly ONE block barrier per k-step.  At the top of iteration kt the previous
    // barrier has proved every warp is done reading buffer (kt-1)%STAGES, so the refill for stage
    // kt+2 is issued immediately (before compute) and never stalls behind other warps.  The wait at
    // the end of the body leaves one group in flight, i.e. wait_group(STAGES-2), and the barrier
    // then both publishes stage kt+1 and frees buffer kt%STAGES for the next refill.
    for (int kt = 0; kt < NUM_K_STEPS; ++kt) {
        const int pf = kt + STAGES - 1;
        if (pf < NUM_K_STEPS)
            load_tile(A, B, sbase + (pf % STAGES) * (STAGE_H * 2), bm, bn, pf * BK, tid);
        cp_commit();   // unconditional: keeps exactly one group per stage in the FIFO

        const char* cur = sbase + (kt % STAGES) * (STAGE_H * 2);
        const __half* As = reinterpret_cast<const __half*>(cur);
        const __half* Bs = As + AS_H;
#pragma unroll
        for (int kf = 0; kf < BK / 16; ++kf) {
#pragma unroll
            for (int i = 0; i < MF; ++i)
                wmma::load_matrix_sync(a[i], As + (arow + i * 16) * AS_LD + kf * 16, AS_LD);
#pragma unroll
            for (int j = 0; j < NF; ++j)
                wmma::load_matrix_sync(b[j], Bs + (kf * 16) * BS_LD + bcol + j * 16, BS_LD);
#pragma unroll
            for (int i = 0; i < MF; ++i)
#pragma unroll
                for (int j = 0; j < NF; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }

        cp_wait<STAGES - 2>();   // stage kt+1 complete in this thread
        __syncthreads();         // publish stage kt+1, prove stage kt fully consumed
    }

    // Epilogue: one padded 16x32 float buffer per warp, then float4 stores to C.
    float* Cs = reinterpret_cast<float*>(sbase);
    float* my = Cs + warp * (16 * EPI_LD);
    const int col0 = bn + bcol;
#pragma unroll
    for (int i = 0; i < MF; ++i) {
        wmma::store_matrix_sync(my, acc[i][0], EPI_LD, wmma::mem_row_major);
        wmma::store_matrix_sync(my + 16, acc[i][1], EPI_LD, wmma::mem_row_major);
        __syncwarp();
        const int row0 = bm + arow + i * 16;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = (lane >> 2) + p * 8;
            const int c = (lane & 3) << 3;
            const float4 v0 = *reinterpret_cast<const float4*>(my + r * EPI_LD + c);
            const float4 v1 = *reinterpret_cast<const float4*>(my + r * EPI_LD + c + 4);
            float* dst = C + static_cast<std::size_t>(row0 + r) * N + col0 + c;
            *reinterpret_cast<float4*>(dst) = v0;
            *reinterpret_cast<float4*>(dst + 4) = v1;
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    gemm_kernel<<<NUM_BLOCKS, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
