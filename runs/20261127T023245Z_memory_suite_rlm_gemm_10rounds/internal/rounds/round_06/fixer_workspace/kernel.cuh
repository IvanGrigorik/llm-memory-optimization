
// Round 6: round 4's 128x256x32 / 4-stage cp.async / XOR-swizzled GEMM, with the
// two selected strategies applied to the *block-level* producer/consumer chain.
// (1) Producer-consumer conflicts: the kernel is now persistent (grid = #SMs,
//     one block per SM) and loops over output tiles. The serialized boundary of
//     round 4 was the tile epilogue: a block finished with ~128 KB of C stores
//     that no compute overlapped, and every new block paid a cold prologue.
//     Now the next tile's cp.async prologue is issued (behind one barrier that
//     frees the stages) *before* the previous tile's accumulators are written
//     out, so the C store burst and its DRAM drain overlap the freshly issued
//     loads and the block launch overhead disappears.
// (2) Exposed load latency: unchanged deep 4-stage pipeline (wait_group(2),
//     B's 16 KB issued before A's 8 KB, commit ahead of the tile's mma) plus
//     cp.async.wait_group(0) at the tile tail so a tile that leaves empty
//     commit groups behind cannot leak them into the next tile's accounting;
//     the fast-path epilogue drops all bounds checks.
// Everything else is round 4 verbatim: 16-byte XOR swizzle (no padding) so
// 4*24 KB = 98304 B fits the 101376 B opt-in budget, 8 warps of 64x64 warp
// tiles, mma.m16n8k16 + ldmatrix.x4/x4.trans, GROUP_M=8 swizzle, float2 __stcs
// epilogue and a predicated scalar fallback for ragged / K%32!=0 shapes.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_v6 {
constexpr int BM = 128, BN = 256, BK = 32;    // block tile
constexpr int THREADS = 256;                  // 8 warps -> 2x4 warp grid
constexpr int STAGES = 4;                     // cp.async pipeline depth
constexpr int A_STAGE = BM * BK;              // halves per A stage (8 KB)
constexpr int B_STAGE = BK * BN;              // halves per B stage (16 KB)
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);
constexpr int GROUP_M = 8;                    // block swizzle for L2 reuse
constexpr int WARP_M = 64, WARP_N = 64;       // per-warp output tile
constexpr int KSTEPS = BK / 16;               // k16 mma steps per stage
constexpr int CH_A = (BM * BK / 8) / THREADS;  // 16B chunks per thread, A tile
constexpr int CH_B = (BK * BN / 8) / THREADS;  // 16B chunks per thread, B tile

// 16-byte-granular XOR swizzle: chunk ci of row r lives at chunk ci ^ f(r).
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

// Accumulate BK/16 k-steps of a staged tile into the 4x8x4 register tile.
__device__ __forceinline__ void compute_stage(const __half* As, const __half* Bs, float (&acc)[4][8][4],
                                              int wr, int wc, int lane) {
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
        unsigned af[4][4], bf[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) load_a_frag(af[i], As, wr, i, ks, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) load_b_frag(bf[j], Bs, wc, j, ks, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma16816(acc[i][2 * j + h], af[i], &bf[j][2 * h]);
    }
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

// Registers -> C. float2 streaming stores so each 4-lane group covers exactly
// one 32 B sector of C; `full` skips every bound check for interior tiles.
__device__ __forceinline__ void store_tile(const float (&acc)[4][8][4], float* __restrict__ C,
                                           int bm, int bn, int wr, int wc, int lane, int M, int N,
                                           bool full) {
    const int lr = lane >> 2, lc = (lane & 3) << 1;
    const bool cvec = ((N & 1) == 0) && ((reinterpret_cast<std::size_t>(C) & 7) == 0);
    if (full && cvec) {
        float* base = C + (std::size_t)(bm + wr + lr) * N + (bn + wc + lc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float* p0 = base + (std::size_t)(i * 16) * N;
            float* p1 = p0 + (std::size_t)8 * N;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                __stcs(reinterpret_cast<float2*>(p0 + j * 8), make_float2(acc[i][j][0], acc[i][j][1]));
                __stcs(reinterpret_cast<float2*>(p1 + j * 8), make_float2(acc[i][j][2], acc[i][j][3]));
            }
        }
        return;
    }
    const int c0base = bn + wc + lc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0 = bm + wr + i * 16 + lr;
        const int r1 = r0 + 8;
        float* p0 = C + (std::size_t)(r0 < M ? r0 : M - 1) * N;
        float* p1 = C + (std::size_t)(r1 < M ? r1 : M - 1) * N;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c0 = c0base + j * 8;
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
}  // namespace gemm_v6

__global__ void __launch_bounds__(gemm_v6::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
            int M, int N, int K) {
    using namespace gemm_v6;
    extern __shared__ __align__(16) char smem_raw[];
    __half* AsAll = reinterpret_cast<__half*>(smem_raw);
    __half* BsAll = AsAll + STAGES * A_STAGE;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int wr = wm * WARP_M, wc = wn * WARP_N;

    const int num_pid_n = (N + BN - 1) / BN;
    const int num_pid_m = (M + BM - 1) / BM;
    const int num_tiles = num_pid_m * num_pid_n;
    const std::size_t align = reinterpret_cast<std::size_t>(A) | reinterpret_cast<std::size_t>(B);

    float acc[4][8][4];
    int pbm = 0, pbn = 0;
    bool prev = false, pfull = false;

    // Persistent loop: one block per SM walks the grouped tile order.
    for (int pid = blockIdx.x; pid < num_tiles; pid += gridDim.x) {
        const int gsz = GROUP_M * num_pid_n;
        const int gid = pid / gsz;
        const int first_m = gid * GROUP_M;
        const int rem_m = num_pid_m - first_m;
        const int grows = rem_m < GROUP_M ? rem_m : GROUP_M;
        const int pid_m = first_m + ((pid % gsz) % grows);
        const int pid_n = (pid % gsz) / grows;
        const int bm = pid_m * BM, bn = pid_n * BN;

        const bool fast = (bm + BM <= M) && (bn + BN <= N) && (K % BK == 0) && (N % 8 == 0) &&
                          ((align & 15) == 0);

        // All warps are done reading the stages of the previous tile.
        __syncthreads();

        if (fast) {
            // Prologue of *this* tile goes out first; its latency overlaps the
            // previous tile's C stores issued just below.
#pragma unroll
            for (int s = 0; s < STAGES - 1; ++s) {
                if (s * BK < K)
                    load_stage(AsAll + s * A_STAGE, BsAll + s * B_STAGE, A, B, bm, bn, s * BK, tid, N, K);
                cp_commit();
            }
        }

        // Drain the previous tile's accumulators while the loads fly.
        if (prev) store_tile(acc, C, pbm, pbn, wr, wc, lane, M, N, pfull);

#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

        if (fast) {
            int s = 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                cp_wait<STAGES - 2>();   // two tile groups still in flight
                __syncthreads();
                int sn = s + STAGES - 1;
                if (sn >= STAGES) sn -= STAGES;
                const int kn = k0 + (STAGES - 1) * BK;
                if (kn < K) load_stage(AsAll + sn * A_STAGE, BsAll + sn * B_STAGE, A, B, bm, bn, kn, tid, N, K);
                cp_commit();
                compute_stage(AsAll + s * A_STAGE, BsAll + s * B_STAGE, acc, wr, wc, lane);
                ++s;
                if (s >= STAGES) s = 0;
            }
            // Clears the empty commit groups left by the K tail so the next
            // tile starts from a clean pipeline.
            cp_wait<0>();
        } else {
            // Edge blocks (ragged M/N or K not a multiple of BK): predicated
            // scalar fills into the same swizzled layout.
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
        pbm = bm;
        pbn = bn;
        pfull = fast;
        prev = true;
    }
    if (prev) store_tile(acc, C, pbm, pbn, wr, wc, lane, M, N, pfull);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    using namespace gemm_v6;
    static int sm_count = 0;
    if (sm_count == 0) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        if (sm_count <= 0) sm_count = 1;
    }
    const int tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    int grid = tiles < sm_count ? tiles : sm_count;
    if (grid < 1) grid = 1;
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
}
