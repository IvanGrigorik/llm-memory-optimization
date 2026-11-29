
// Round 1: FP16 x FP16 -> FP32 tensor-core GEMM with a cp.async multi-stage pipeline.
// Changes vs baseline: (1) 3-stage cp.async pipeline instead of a synchronous
// global->shared copy + double __syncthreads (exposed load latency);
// (2) all global traffic moved as 16-byte cp.async chunks (vectorized loads);
// (3) shared tiles padded by 8 halves so every ldmatrix wavefront touches all
// 32 banks once (bank conflicts); accumulators go straight from registers to C.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_v1 {
constexpr int BM = 128, BN = 128, BK = 32;   // block tile
constexpr int THREADS = 256;                 // 8 warps
constexpr int STAGES = 3;                    // cp.async pipeline depth
constexpr int PAD = 8;                       // 16-byte pad -> conflict-free ldmatrix
constexpr int LDA_S = BK + PAD;              // 40 halves
constexpr int LDB_S = BN + PAD;              // 136 halves
constexpr int A_STAGE = BM * LDA_S;          // halves per A stage
constexpr int B_STAGE = BK * LDB_S;          // halves per B stage
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);
constexpr int GROUP_M = 8;                   // block swizzle for L2 reuse
constexpr int WARP_M = 64, WARP_N = 32;      // per-warp output tile (2x4 warp grid)
constexpr int CH_A = (BM * BK / 8) / THREADS;  // 16B chunks per thread, A tile
constexpr int CH_B = (BK * BN / 8) / THREADS;  // 16B chunks per thread, B tile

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
    const int c = ks * 16 + ((lane >> 4) << 3);
    ldm_x4(af, smem_u32(As + r * LDA_S + c));
}

// One k16 x n16 B fragment (n columns wc+j*16..) via ldmatrix.x4.trans.
__device__ __forceinline__ void load_b_frag(unsigned* bf, const __half* Bs, int wc, int j, int ks, int lane) {
    const int r = ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
    const int c = wc + j * 16 + ((lane >> 4) << 3);
    ldm_x4_trans(bf, smem_u32(Bs + r * LDB_S + c));
}

// Accumulate BK/16 k-steps of a staged tile into the 4x4x4 register tile.
__device__ __forceinline__ void compute_stage(const __half* As, const __half* Bs, float (&acc)[4][4][4],
                                              int wr, int wc, int lane) {
#pragma unroll
    for (int ks = 0; ks < BK / 16; ++ks) {
        unsigned af[4][4], bf[2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) load_a_frag(af[i], As, wr, i, ks, lane);
#pragma unroll
        for (int j = 0; j < 2; ++j) load_b_frag(bf[j], Bs, wc, j, ks, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) mma16816(acc[i][2 * j + h], af[i], &bf[j][2 * h]);
    }
}

// Stage one BK-deep slice of A and B with 16-byte cp.async copies.
__device__ __forceinline__ void load_stage(__half* As, __half* Bs, const __half* __restrict__ A,
                                           const __half* __restrict__ B, int bm, int bn, int k0, int tid,
                                           int N, int K) {
#pragma unroll
    for (int t = 0; t < CH_A; ++t) {
        const int cid = tid + t * THREADS;
        const int r = cid / (BK / 8), cc = (cid % (BK / 8)) * 8;
        cp_async16(As + r * LDA_S + cc, A + (std::size_t)(bm + r) * K + (k0 + cc));
    }
#pragma unroll
    for (int t = 0; t < CH_B; ++t) {
        const int cid = tid + t * THREADS;
        const int r = cid / (BN / 8), cc = (cid % (BN / 8)) * 8;
        cp_async16(Bs + r * LDB_S + cc, B + (std::size_t)(k0 + r) * N + (bn + cc));
    }
}
}  // namespace gemm_v1

__global__ void __launch_bounds__(gemm_v1::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                               const __half* __restrict__ B,
                                                               float* __restrict__ C, int M, int N, int K) {
    using namespace gemm_v1;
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

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Fast path needs full tiles, K a multiple of BK and 16B-aligned rows/pointers.
    const std::size_t align = reinterpret_cast<std::size_t>(A) | reinterpret_cast<std::size_t>(B);
    const bool fast = (bm + BM <= M) && (bn + BN <= N) && (K % BK == 0) && (N % 8 == 0) &&
                      ((align & 15) == 0);

    if (fast) {
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s * BK < K) load_stage(AsAll + s * A_STAGE, BsAll + s * B_STAGE, A, B, bm, bn, s * BK, tid, N, K);
            cp_commit();
        }
        int s = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            cp_wait<STAGES - 2>();
            __syncthreads();
            compute_stage(AsAll + s * A_STAGE, BsAll + s * B_STAGE, acc, wr, wc, lane);
            int sn = s + STAGES - 1;
            if (sn >= STAGES) sn -= STAGES;
            const int kn = k0 + (STAGES - 1) * BK;
            if (kn < K) load_stage(AsAll + sn * A_STAGE, BsAll + sn * B_STAGE, A, B, bm, bn, kn, tid, N, K);
            cp_commit();
            ++s;
            if (s >= STAGES) s = 0;
        }
    } else {
        // Edge blocks (ragged M/N or K not a multiple of BK): predicated scalar fills.
        const __half zero = __float2half(0.0f);
        for (int k0 = 0; k0 < K; k0 += BK) {
            for (int e = tid; e < BM * BK; e += THREADS) {
                const int r = e / BK, c = e - r * BK, gr = bm + r, gc = k0 + c;
                AsAll[r * LDA_S + c] = (gr < M && gc < K) ? A[(std::size_t)gr * K + gc] : zero;
            }
            for (int e = tid; e < BK * BN; e += THREADS) {
                const int r = e / BN, c = e - r * BN, gr = k0 + r, gc = bn + c;
                BsAll[r * LDB_S + c] = (gr < K && gc < N) ? B[(std::size_t)gr * N + gc] : zero;
            }
            __syncthreads();
            compute_stage(AsAll, BsAll, acc, wr, wc, lane);
            __syncthreads();
        }
    }

    // Epilogue: accumulators go straight from registers to C, bounds-checked.
    const int lr = lane >> 2, lc = (lane & 3) << 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0 = bm + wr + i * 16 + lr;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = bn + wc + j * 8 + lc;
            // streaming stores keep C from evicting the A/B tiles that are reused from L2
            if (r0 < M) {
                if (c0 < N) __stcs(&C[(std::size_t)r0 * N + c0], acc[i][j][0]);
                if (c0 + 1 < N) __stcs(&C[(std::size_t)r0 * N + c0 + 1], acc[i][j][1]);
            }
            if (r1 < M) {
                if (c0 < N) __stcs(&C[(std::size_t)r1 * N + c0], acc[i][j][2]);
                if (c0 + 1 < N) __stcs(&C[(std::size_t)r1 * N + c0 + 1], acc[i][j][3]);
            }
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    using namespace gemm_v1;
    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        smem_attr_set = true;
    }
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
}
