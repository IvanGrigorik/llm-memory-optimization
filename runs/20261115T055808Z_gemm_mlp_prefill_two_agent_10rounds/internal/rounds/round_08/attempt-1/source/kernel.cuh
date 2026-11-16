// FP16 x FP16 -> FP32 tensor-core GEMM, specialized for M=8192, N=28672, K=8192.
// Round 8 keeps round 6's 128x256x32 CTA tile, 8 warps (64x64 warp tile, MT=4/NT=8, 128 FP32
// accumulators/thread), XOR-swizzled shared tiles, the 4-stage cp.async ring and the 16x8 L2
// block group, and applies the two selected strategies to the producer/consumer pipeline.
// (1) Producer-consumer conflicts: the refill issue is taken off the consumer's critical path.
//     The six cp.async of the next stage are issued *between* the A ldmatrix burst and the B
//     ldmatrix burst of the current k-step, so the producer's issue slots hide under the LDS
//     latency of the first burst and the 32-mma tensor burst of a slice is never interrupted by
//     producer instructions. All producer addresses (global base pointer + swizzled shared
//     slot) are precomputed once before the k-loop, so a refill costs six cp.async, two pointer
//     adds and one commit per k-step instead of ~30 index ALU ops on the critical path.
// (2) Exposed load latency: the ring stays 4 stages deep with three committed groups and the
//     cp.async.wait_group(2) placed after all mma, so two whole tiles (48 KB) stay in flight
//     during every compute step and a warp only blocks when its next stage is still in DRAM.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 8192, N = 28672, K = 8192;

constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;
constexpr int NWARP = THREADS / 32;             // 8 warps
constexpr int WM = 2, WN = NWARP / WM;          // 2 x 4 warp grid
constexpr int WARP_M = BM / WM;                 // 64 rows per warp
constexpr int WARP_N = BN / WN;                 // 64 cols per warp
constexpr int MT = WARP_M / 16;                 // 4 m16 tiles
constexpr int NT = WARP_N / 8;                  // 8 n8 tiles
constexpr int NG = NT / 2;                      // 4 B ldmatrix.x4 groups
constexpr int STAGES = 4;                       // cp.async pipeline depth

constexpr int AS_H = BM * BK;                   // 4096 halves (64 B rows, XOR swizzled)
constexpr int BS_H = BK * BN;                   // 8192 halves (512 B rows, XOR swizzled)
constexpr int STAGE_H = AS_H + BS_H;            // 12288 halves = 24576 B per stage
constexpr int SMEM_BYTES = STAGES * STAGE_H * 2 + 32;

constexpr int NUM_M_TILES = M / BM;             // 64
constexpr int NUM_N_TILES = N / BN;             // 112
constexpr int GM = 16, GN = 8;                  // 128-block group, ~64 MB in the 96 MB L2
constexpr int GRP_N = NUM_N_TILES / GN;         // 14
constexpr int BLOCKS_PER_GROUP = GM * GN;       // 128
constexpr int NUM_BLOCKS = NUM_M_TILES * NUM_N_TILES;
constexpr int NUM_K_STEPS = K / BK;             // 256
static_assert(NUM_M_TILES % GM == 0 && NUM_N_TILES % GN == 0, "group tiling");
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "fixed shape tiling");
static_assert(SMEM_BYTES <= 101376, "fits the opt-in shared memory cap");
}  // namespace gemm_opt

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NG_>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NG_)); }

__device__ __forceinline__ void ldsm4(const void* p, unsigned* r) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ __forceinline__ void ldsm4t(const void* p, unsigned* r) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ __forceinline__ void mma16816(float* d, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(gemm_opt::THREADS, 1) gemm_kernel(const __half* __restrict__ A,
                                                                  const __half* __restrict__ B,
                                                                  float* __restrict__ C) {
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

    const int arow = wm * WARP_M;
    const int bcol = wn * WARP_N;

    // Per-lane ldmatrix addressing (lane geometry is fixed for the whole k-loop).
    const int a_l = lane & 15;               // row inside the 16-row A tile
    const int a_half = (lane >> 4) & 1;      // second 16B k-chunk of the k16 slice
    const int a_lo = lane & 7;
    const int b_row = lane & 15;             // row (k) inside the k16 slice
    const int b_xor = lane & 7;
    const int b_half = (lane >> 4) & 1;
    const int cb0 = bcol >> 3;               // first 16B n-chunk of this warp
    int offA[MT], offB[NG];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int rg = ((arow + 16 * i) >> 3) + (a_l >> 3);
        offA[i] = (rg * 32 + a_half * 8 + a_lo) * 16;
    }
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int chunk = cb0 + 2 * g + b_half;
        offB[g] = (b_row * 32 + (chunk ^ b_xor)) * 16;
    }

    // Producer descriptors: this thread's six 16-byte global->shared copies. The shared slots
    // are constant for the whole kernel, the global sources only shift by a k-dependent amount.
    unsigned dstA[2], dstB[4];
    const __half* srcA[2];
    const __half* srcB[4];
#pragma unroll
    for (int p = 0; p < 2; ++p) {            // 512 A chunks over 256 threads
        const int e = tid + p * THREADS;
        const int r = e >> 2;                // 0..127
        const int c = e & 3;                 // 16B chunk inside the 64B A row
        const int slot = ((r >> 3) << 5) + (c << 3) + (r & 7);
        dstA[p] = static_cast<unsigned>(slot) * 16u;
        srcA[p] = A + static_cast<std::size_t>(bm + r) * K + c * 8;
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {            // 1024 B chunks over 256 threads
        const int e = tid + p * THREADS;
        const int rr = e >> 5;               // 0..31 (k row)
        const int cc = e & 31;               // 16B chunk along n
        const int slot = (rr << 5) + (cc ^ (rr & 7));
        dstB[p] = static_cast<unsigned>(AS_H * 2) + static_cast<unsigned>(slot) * 16u;
        srcB[p] = B + static_cast<std::size_t>(bn + cc * 8) + static_cast<std::size_t>(rr) * N;
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j][0] = 0.f; acc[i][j][1] = 0.f; acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
        }

    // Prologue: fill STAGES-1 pipeline buffers, then wait so stage 0 is complete.
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        char* st = sbase + s * (STAGE_H * 2);
        const int koffA = s * BK;
        const std::size_t koffB = static_cast<std::size_t>(s * BK) * N;
#pragma unroll
        for (int i = 0; i < 2; ++i) cp_async16(st + dstA[i], srcA[i] + koffA);
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(st + dstB[i], srcB[i] + koffB);
        cp_commit();
    }
    cp_wait<STAGES - 2>();
    __syncthreads();

    // Steady state: ONE barrier per k-step. The previous barrier proved every warp finished
    // reading buffer (kt-1)%STAGES, so the refill of stage kt+STAGES-1 may target it. The refill
    // is issued between the two ldmatrix bursts so it never delays the consumer's first LDS
    // access and never splits a tensor burst.
    for (int kt = 0; kt < NUM_K_STEPS; ++kt) {
        const int pf = kt + STAGES - 1;
        char* nst = sbase + (pf % STAGES) * (STAGE_H * 2);
        const int koffA = pf * BK;
        const std::size_t koffB = static_cast<std::size_t>(pf * BK) * N;
        const bool tail = (pf >= NUM_K_STEPS);

        const char* cur = sbase + (kt % STAGES) * (STAGE_H * 2);
        const char* As = cur;
        const char* Bs = cur + AS_H * 2;

        unsigned a[MT][4];
        unsigned b[NG][4];

        // slice 0 (k halves 0..15): A burst first, then the producer issue in its shadow.
#pragma unroll
        for (int i = 0; i < MT; ++i) ldsm4(As + offA[i], a[i]);
        if (!tail) {
#pragma unroll
            for (int i = 0; i < 2; ++i) cp_async16(nst + dstA[i], srcA[i] + koffA);
#pragma unroll
            for (int i = 0; i < 4; ++i) cp_async16(nst + dstB[i], srcB[i] + koffB);
        }
        cp_commit();   // unconditional: keeps exactly one group per stage in the FIFO
#pragma unroll
        for (int g = 0; g < NG; ++g) ldsm4t(Bs + offB[g], b[g]);
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) mma16816(acc[i][j], a[i], &b[j >> 1][(j & 1) << 1]);

        // slice 1 (k halves 16..31): its ldmatrix issue overlaps the in-flight slice-0 mma.
        {
            const char* pa = As + 256;       // 2 chunks of 16 B along k
            const char* pb = Bs + 8192;      // 16 rows of 512 B
#pragma unroll
            for (int i = 0; i < MT; ++i) ldsm4(pa + offA[i], a[i]);
#pragma unroll
            for (int g = 0; g < NG; ++g) ldsm4t(pb + offB[g], b[g]);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) mma16816(acc[i][j], a[i], &b[j >> 1][(j & 1) << 1]);
        }

        cp_wait<STAGES - 2>();   // stage kt+1 complete in this thread
        __syncthreads();         // publish stage kt+1, prove stage kt fully consumed
    }

    // Epilogue: m16n8 accumulator layout -> streaming float2 stores to C (every element written).
    const int er = lane >> 2;            // row inside the 8-row half of a fragment
    const int ec = (lane & 3) << 1;      // column inside the 8-column fragment
    const int col0 = bn + bcol;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int row0 = bm + arow + 16 * i + er;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            float* dst = C + static_cast<std::size_t>(row0) * N + (col0 + 8 * j + ec);
            __stcs(reinterpret_cast<float2*>(dst), make_float2(acc[i][j][0], acc[i][j][1]));
            __stcs(reinterpret_cast<float2*>(dst + 8 * N),
                   make_float2(acc[i][j][2], acc[i][j][3]));
        }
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
