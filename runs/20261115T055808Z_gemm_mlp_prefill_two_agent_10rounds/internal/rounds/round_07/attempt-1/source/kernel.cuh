// FP16 x FP16 -> FP32 tensor-core GEMM, specialized for M=8192, N=28672, K=8192.
// Built on round 4 (128x256x32 CTA tile, 512 threads / 16 warps in a 2x8 grid, XOR-swizzled
// shared tiles, 4-stage cp.async, ldmatrix + mma.sync m16n8k16) and applies the two
// selected strategies.
// (1) Missing reuse: the L2 tile group grows 16x4 -> 16x8 = 128 CTAs, i.e. the size of the
//     ~142-CTA resident set, so one wave shares its A panel (16*128 rows) and B panel
//     (8*256 cols): A is re-read 14x and B 4x instead of 28x/4x, which drops the A+B DRAM
//     traffic from ~5.4 GB to ~3.6 GB. C is written with streaming __stcs stores so the
//     896 MB output is evicted first and does not push the A/B panels out of the 96 MB L2.
// (2) Exposed load latency: global loads are already fully asynchronous - the 4-stage
//     cp.async ring issues the refill of stage kt+3 before the compute of stage kt and
//     waits with wait_group(2) only at the end of the body, so three tile loads (73 KB) stay
//     in flight while a stage is consumed (3 x 2048 cycles of slack vs a ~700 cycle DRAM
//     latency), with a single __syncthreads per k-step. The 128-register budget at 512
//     threads is spent on the 64 accumulators, so instead of fragment double buffering the
//     exposed-latency pressure is cut by the traffic reduction above.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 8192, N = 28672, K = 8192;

constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 512;
constexpr int NWARP = THREADS / 32;             // 16 warps
constexpr int WM = 2, WN = NWARP / WM;          // 2 x 8 warp grid
constexpr int WARP_M = BM / WM;                 // 64 rows per warp
constexpr int WARP_N = BN / WN;                 // 32 cols per warp
constexpr int MT = WARP_M / 16;                 // 4 m16 tiles
constexpr int NT = WARP_N / 8;                  // 4 n8 tiles
constexpr int STAGES = 4;                       // cp.async pipeline depth

constexpr int AS_H = BM * BK;                   // 4096 halves (64 B rows)
constexpr int BS_H = BK * BN;                   // 8192 halves (512 B rows)
constexpr int STAGE_H = AS_H + BS_H;            // 12288 halves = 24576 B per stage
constexpr int PIPE_BYTES = STAGES * STAGE_H * 2;
constexpr int SMEM_BYTES = PIPE_BYTES + 32;

constexpr int NUM_M_TILES = M / BM;             // 64
constexpr int NUM_N_TILES = N / BN;             // 112
constexpr int GM = 16, GN = 8;                  // 128-block group == resident CTA set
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
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NG)); }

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

// Coalesced 16-byte-per-thread global -> shared copy of one A/B k-slice into a swizzled stage.
__device__ __forceinline__ void load_tile(const __half* __restrict__ A, const __half* __restrict__ B,
                                          char* stage, int bm, int bn, int k0, int tid) {
    using namespace gemm_opt;
    char* As = stage;
    char* Bs = stage + AS_H * 2;
    {
        const int r = tid >> 2;              // 0..127
        const int c = tid & 3;               // 16B chunk inside the 64B A row
        const int slot = ((r >> 3) << 5) + (c << 3) + (r & 7);
        cp_async16(As + slot * 16, A + static_cast<std::size_t>(bm + r) * K + (k0 + c * 8));
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int e = tid + p * THREADS;
        const int rr = e >> 5;               // 0..31
        const int cc = e & 31;               // 0..31 (16B chunks along n)
        const int slot = (rr << 5) + (cc ^ (rr & 7));
        cp_async16(Bs + slot * 16, B + static_cast<std::size_t>(k0 + rr) * N + (bn + cc * 8));
    }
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
    int offA[MT], offB[2];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int rg = ((arow + 16 * i) >> 3) + (a_l >> 3);
        offA[i] = (rg * 32 + a_half * 8 + a_lo) * 16;
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int chunk = cb0 + 2 * g + b_half;
        offB[g] = (b_row * 32 + (chunk ^ b_xor)) * 16;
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
        load_tile(A, B, sbase + s * (STAGE_H * 2), bm, bn, s * BK, tid);
        cp_commit();
    }
    cp_wait<STAGES - 2>();
    __syncthreads();

    // Steady state: ONE barrier per k-step. The previous barrier proved every warp finished
    // reading buffer (kt-1)%STAGES, so the refill for kt+STAGES-1 is issued before compute and
    // never waits behind other warps; the trailing wait_group(STAGES-2) leaves three groups in
    // flight, so two whole tiles are still loading while stage kt is consumed.
    for (int kt = 0; kt < NUM_K_STEPS; ++kt) {
        const int pf = kt + STAGES - 1;
        if (pf < NUM_K_STEPS)
            load_tile(A, B, sbase + (pf % STAGES) * (STAGE_H * 2), bm, bn, pf * BK, tid);
        cp_commit();   // unconditional: keeps exactly one group per stage in the FIFO

        const char* cur = sbase + (kt % STAGES) * (STAGE_H * 2);
        const char* As = cur;
        const char* Bs = cur + AS_H * 2;
#pragma unroll
        for (int kf = 0; kf < 2; ++kf) {
            unsigned a[MT][4];
            unsigned b[2][4];
            const char* pa = As + kf * 256;      // 2 * kf chunks of 16 B along k
            const char* pb = Bs + kf * 8192;     // 16 * kf rows of 512 B
#pragma unroll
            for (int i = 0; i < MT; ++i) ldsm4(pa + offA[i], a[i]);
#pragma unroll
            for (int g = 0; g < 2; ++g) ldsm4t(pb + offB[g], b[g]);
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
