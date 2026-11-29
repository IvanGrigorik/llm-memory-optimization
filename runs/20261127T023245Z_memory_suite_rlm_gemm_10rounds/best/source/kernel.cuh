// Round 10: round 9's 128x256x32 / 4-stage cp.async / 16-byte-XOR-swizzled
// tensor-core GEMM (256 threads, 8 warps of 64x64, mma.m16n8k16 +
// ldmatrix.x4/.trans, GROUP_M=8, 98304 B opt-in shared, 1 block/SM) with the
// two selected strategies applied to the tile *schedule*, not the inner loop.
// Round 9 rewrote the warp inner loop as one pipeline over the eight
// (k16 x n16) groups and lost 30% (5.582x -> 3.947x); that rewrite is reverted
// here to round 8's proven mma_kstep form, which is the fastest measured.
// (1) Producer-consumer conflicts -- the block-wide handshake
//     (cp.async.wait_group -> __syncthreads -> issue+commit the copy for tile
//     i+3) is moved out of the tile boundary and into the *middle* of the tile,
//     between k16 step 0 and k16 step 1. Only a barrier placed after the wait
//     can make a cp.async tile visible to every warp (completion is tracked per
//     thread), so the wait is tightened to wait_group(1): it then already
//     guarantees tile i+1, which lets step 0 of the next tile be issued before
//     the next barrier. Stage-overwrite safety is unchanged: the stage freed at
//     tile i+3 is the one read at tile i-1, and every warp has finished it
//     before the mid-tile barrier of tile i.
// (2) Exposed load latency -- consequence of (1): the tile boundary now has no
//     barrier at all, so the four A ldmatrix of the next tile's first k-step
//     issue straight after the previous tile's 32 mma, and their shared-memory
//     latency (previously exposed by all eight warps at once, right after the
//     barrier) is covered by mma still queued in the tensor pipe. The wait and
//     the six cp.async of the next copy are likewise issued while step 0's mma
//     drain, instead of delaying the tile's first mma. Prologue issues the
//     three prefetch groups before the accumulator clear, then one
//     wait_group(2) + barrier before the first tile.
// (3) Missing reuse -- tile shape, GROUP_M=8 grouped block order and the
//     padding-free 16-B XOR swizzle are kept: per block A strip (1 MB) is
//     reused by 16 n-blocks and each B strip (2 MB) by 8 m-blocks out of the
//     96 MB L2, and the swizzle costs no shared memory, which is what lets
//     four 24 KB stages fit in the 99 KB opt-in budget.
// Fast-path epilogue stays branch free (float2 __stcs); ragged M/N or
// K%BK!=0 blocks keep the predicated scalar fill and the checked epilogue.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_v4 {
constexpr int BM = 128, BN = 256, BK = 32;    // block tile
constexpr int THREADS = 256;                  // 8 warps -> 2x4 warp grid
constexpr int STAGES = 4;                     // cp.async pipeline depth
constexpr int A_STAGE = BM * BK;              // halves per A stage (8 KB)
constexpr int B_STAGE = BK * BN;              // halves per B stage (16 KB)
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);
constexpr int GROUP_M = 8;                    // block swizzle for L2 reuse
constexpr int WARP_M = 64, WARP_N = 64;       // per-warp output tile
constexpr int KSTEPS = BK / 16;               // k16 mma steps per stage
constexpr int NGROUPS = KSTEPS * (WARP_N / 16);  // n16 column groups per stage
constexpr int CH_A = (BM * BK / 8) / THREADS;  // 16B chunks per thread, A tile
constexpr int CH_B = (BK * BN / 8) / THREADS;  // 16B chunks per thread, B tile

// 16-byte-granular XOR swizzle: chunk ci of row r lives at chunk ci ^ f(r).
// A rows are 4 chunks (64 B), B rows 32 chunks (512 B). For eight consecutive
// rows the swizzled byte offsets cover eight distinct 16-B bank groups, so each
// ldmatrix phase is one conflict-free wavefront set.
__device__ __forceinline__ int a_off(int r, int ci) {
    return r * BK + (((ci ^ ((r >> 1) & 3)) & 3) << 3);
}
__device__ __forceinline__ int b_off(int r, int ci) {
    return r * BN + (((ci ^ (r & 7)) & 31) << 3);
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(__half* dst, const __half* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldm_x4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldm_x4_trans(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// One 16x16 A fragment (rows wr+i*16.., k columns ks*16..) via ldmatrix.x4.
__device__ __forceinline__ void load_a_frag(unsigned* af, const __half* As, int wr, int i, int ks, int lane) {
    const int r = wr + i * 16 + (lane & 15);
    const int ci = ks * 2 + (lane >> 4);
    ldm_x4(af, smem_u32(As + a_off(r, ci)));
}

// One k16 x n16 B fragment (n columns wc+j*16..) via ldmatrix.x4.trans.
__device__ __forceinline__ void load_b_frag(unsigned* bf, const __half* Bs, int wc, int j, int ks, int lane) {
    const int r = ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
    const int ci = (wc >> 3) + j * 2 + (lane >> 4);
    ldm_x4_trans(bf, smem_u32(Bs + b_off(r, ci)));
}

// One k16 mma step: the A fragments of the *next* k-step are fetched into the
// other register set first (they are only read next step, so that ldmatrix
// latency is covered by this step's 32 mma), then B is walked one n16 column at
// a time with its ldmatrix hidden behind the previous column's eight mma.
template <int KS>
__device__ __forceinline__ void mma_kstep(const __half* As, const __half* Bs, float (&acc)[4][8][4],
                                          unsigned (&cur)[4][4], unsigned (&nxt)[4][4],
                                          int wr, int wc, int lane) {
    (void)nxt;
    if (KS + 1 < KSTEPS) {
#pragma unroll
        for (int i = 0; i < 4; ++i) load_a_frag(nxt[i], As, wr, i, KS + 1, lane);
    }
    unsigned bf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        load_b_frag(bf, Bs, wc, j, KS, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) mma16816(acc[i][2 * j + h], cur[i], &bf[2 * h]);
    }
}

// Both k-steps back to back, used by the ragged path (no mid-tile barrier).
__device__ __forceinline__ void compute_stage(const __half* As, const __half* Bs, float (&acc)[4][8][4],
                                              int wr, int wc, int lane) {
    static_assert(KSTEPS == 2, "fragment pipeline is written for two k16 steps");
    unsigned a0[4][4], a1[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) load_a_frag(a0[i], As, wr, i, 0, lane);
    mma_kstep<0>(As, Bs, acc, a0, a1, wr, wc, lane);
    mma_kstep<1>(As, Bs, acc, a1, a0, wr, wc, lane);
}

// Stage one BK-deep slice of A and B with 16-byte cp.async copies.
// B (16 KB) is issued before A (8 KB) so the larger copy starts first.
__device__ __forceinline__ void load_stage(__half* As, __half* Bs, const __half* __restrict__ A,
                                           const __half* __restrict__ B, int bm, int bn, int k0, int tid,
                                           int N, int K) {
#pragma unroll
    for (int t = 0; t < CH_B; ++t) {
        const int cid = tid + t * THREADS;
        const int r = cid >> 5, ci = cid & 31;
        cp_async16(Bs + b_off(r, ci), B + (std::size_t)(k0 + r) * N + (bn + ci * 8));
    }
#pragma unroll
    for (int t = 0; t < CH_A; ++t) {
        const int cid = tid + t * THREADS;
        const int r = cid >> 2, ci = cid & 3;
        cp_async16(As + a_off(r, ci), A + (std::size_t)(bm + r) * K + (k0 + ci * 8));
    }
}
}  // namespace gemm_v4

__global__ void __launch_bounds__(gemm_v4::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
            int M, int N, int K) {
    using namespace gemm_v4;
    extern __shared__ __align__(16) char smem_raw[];
    __half* AsAll = reinterpret_cast<__half*>(smem_raw);
    __half* BsAll = AsAll + STAGES * A_STAGE;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int wr = wm * WARP_M, wc = wn * WARP_N;

    // Grouped block order: concurrent blocks share A row-strips and all of B.
    const int num_pid_n = gridDim.x, num_pid_m = gridDim.y;
    const int pid = blockIdx.x + blockIdx.y * num_pid_n;
    const int gsz = GROUP_M * num_pid_n;
    const int gid = pid / gsz;
    const int first_m = gid * GROUP_M;
    const int rem_m = num_pid_m - first_m;
    const int grows = rem_m < GROUP_M ? rem_m : GROUP_M;
    const int pid_m = first_m + ((pid % gsz) % grows);
    const int pid_n = (pid % gsz) / grows;
    const int bm = pid_m * BM, bn = pid_n * BN;

    float acc[4][8][4];

    // Fast path needs full tiles, K a multiple of BK and 16B/8B aligned pointers.
    const std::size_t align = reinterpret_cast<std::size_t>(A) | reinterpret_cast<std::size_t>(B);
    const bool fast = (bm + BM <= M) && (bn + BN <= N) && (K % BK == 0) && (N % 8 == 0) &&
                      ((align & 15) == 0) && ((reinterpret_cast<std::size_t>(C) & 7) == 0);

    if (fast) {
        // Prologue first: the first STAGES-1 tiles are in flight while the
        // 128 accumulator registers are cleared below.
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s * BK < K)
                load_stage(AsAll + s * A_STAGE, BsAll + s * B_STAGE, A, B, bm, bn, s * BK, tid, N, K);
            cp_commit();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

        cp_wait<STAGES - 2>();   // tile 0 landed for this thread ...
        __syncthreads();         // ... and is now visible to every warp

        int s = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            const __half* As = AsAll + s * A_STAGE;
            const __half* Bs = BsAll + s * B_STAGE;
            unsigned a0[4][4], a1[4][4];
            // k16 step 0. Its A fragments are issued straight after the
            // previous tile's mma, so nothing is exposed at the tile boundary.
#pragma unroll
            for (int i = 0; i < 4; ++i) load_a_frag(a0[i], As, wr, i, 0, lane);
            mma_kstep<0>(As, Bs, acc, a0, a1, wr, wc, lane);

            // Producer handshake, off the critical path: the tensor pipe still
            // holds step 0's 32 mma, so this wait and barrier are covered.
            // wait_group(1) already guarantees tile k0+BK for this thread,
            // hence the barrier makes the *next* tile visible to all warps and
            // step 0 of that tile can run before the following barrier.
            cp_wait<1>();
            __syncthreads();
            int sn = s + STAGES - 1;      // stage freed by tile k0-BK
            if (sn >= STAGES) sn -= STAGES;
            const int kn = k0 + (STAGES - 1) * BK;
            if (kn < K) load_stage(AsAll + sn * A_STAGE, BsAll + sn * B_STAGE, A, B, bm, bn, kn, tid, N, K);
            cp_commit();

            mma_kstep<1>(As, Bs, acc, a1, a0, wr, wc, lane);
            ++s;
            if (s >= STAGES) s = 0;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        // Edge blocks (ragged M/N or K not a multiple of BK): predicated scalar
        // fills into the same swizzled layout, so compute_stage is shared.
        const __half zero = __float2half(0.0f);
        for (int k0 = 0; k0 < K; k0 += BK) {
            for (int e = tid; e < BM * BK; e += THREADS) {
                const int r = e / BK, c = e - r * BK, gr = bm + r, gc = k0 + c;
                AsAll[a_off(r, c >> 3) + (c & 7)] = (gr < M && gc < K) ? A[(std::size_t)gr * K + gc] : zero;
            }
            for (int e = tid; e < BK * BN; e += THREADS) {
                const int r = e / BN, c = e - r * BN, gr = k0 + r, gc = bn + c;
                BsAll[b_off(r, c >> 3) + (c & 7)] = (gr < K && gc < N) ? B[(std::size_t)gr * N + gc] : zero;
            }
            __syncthreads();
            compute_stage(AsAll, BsAll, acc, wr, wc, lane);
            __syncthreads();
        }
    }

    if (fast) {
        // Full tile, N%8==0, C 8B aligned: straight-line float2 streaming
        // stores, each 4-lane group covering exactly one 32 B sector of C.
        const int lr = lane >> 2, lc = (lane & 3) << 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float* p0 = C + (std::size_t)(bm + wr + i * 16 + lr) * N + (bn + wc + lc);
            float* p1 = p0 + 8 * (std::size_t)N;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                __stcs(reinterpret_cast<float2*>(p0 + j * 8), make_float2(acc[i][j][0], acc[i][j][1]));
                __stcs(reinterpret_cast<float2*>(p1 + j * 8), make_float2(acc[i][j][2], acc[i][j][3]));
            }
        }
    } else {
        // Edge blocks: float2 streaming stores when N is even and C is 8B
        // aligned, scalar otherwise; every row/col is bounds checked.
        const int lr = lane >> 2, lc = (lane & 3) << 1;
        const bool cvec = ((N & 1) == 0) && ((reinterpret_cast<std::size_t>(C) & 7) == 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = bm + wr + i * 16 + lr;
            const int r1 = r0 + 8;
            float* p0 = C + (std::size_t)(r0 < M ? r0 : M - 1) * N;
            float* p1 = C + (std::size_t)(r1 < M ? r1 : M - 1) * N;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c0 = bn + wc + j * 8 + lc;
                if (cvec) {
                    if (r0 < M && c0 < N)
                        __stcs(reinterpret_cast<float2*>(p0 + c0), make_float2(acc[i][j][0], acc[i][j][1]));
                    if (r1 < M && c0 < N)
                        __stcs(reinterpret_cast<float2*>(p1 + c0), make_float2(acc[i][j][2], acc[i][j][3]));
                } else {
                    if (r0 < M) {
                        if (c0 < N) __stcs(p0 + c0, acc[i][j][0]);
                        if (c0 + 1 < N) __stcs(p0 + c0 + 1, acc[i][j][1]);
                    }
                    if (r1 < M) {
                        if (c0 < N) __stcs(p1 + c0, acc[i][j][2]);
                        if (c0 + 1 < N) __stcs(p1 + c0 + 1, acc[i][j][3]);
                    }
                }
            }
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    using namespace gemm_v4;
    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        smem_attr_set = true;
    }
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
}
