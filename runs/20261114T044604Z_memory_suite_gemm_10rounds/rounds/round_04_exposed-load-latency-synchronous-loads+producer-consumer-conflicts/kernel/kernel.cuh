// FP16 x FP16 -> FP32 GEMM on tensor cores. Only this file is editable.
// Round 4 (built on round 2): same 128x128x32 tile, 256 threads, 2x4 warps, 64x32
// warp tile (MI=4, NJ=4) and the same explicit mma.m16n8k16 + ldmatrix core, but
// the padded shared layout is replaced by a padding-free XOR-swizzled one. A stage
// costs 16 KB instead of 18.5 KB, so 3 stages fit in 48 KB and TWO blocks are
// resident per SM.
//  - Exposed load latency: occupancy doubles from 8 to 16 warps per SM (4 warps
//    per SMSP) and __launch_bounds__(256, 2) caps registers at 128 so the second
//    block really is resident; one block's cp.async wait / __syncthreads stalls are
//    covered by the other block's mma issue.
//  - Producer-consumer conflicts: 3-stage cp.async ring with wait_prior(STAGES-2),
//    the next stage's copies are issued before the current stage's mma, and C is
//    written with streaming (.cs) stores so the 67 MB of output does not evict the
//    A/B panels from the 96 MB L2.
// Swizzles: A is [m][k] with the 8-half chunk XORed by (m>>1)&3, B is [k][n] with
// the chunk XORed by k&7. Both keep the cp.async stores at the 4-wavefront minimum
// and make every ldmatrix wavefront touch 32 distinct banks, with no padding.
// Ragged K/N or unaligned pointers keep a synchronous scalar-fill path with the
// same tiling; the epilogue bounds-checks rows and columns of every store.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <cstddef>
#include <cstdint>

namespace gemm_tile {
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int WARPS_M = 2, WARPS_N = 4;
constexpr int THREADS = WARPS_M * WARPS_N * 32;  // 256
constexpr int WM = BM / WARPS_M;                 // 64 rows per warp
constexpr int WN = BN / WARPS_N;                 // 32 cols per warp
constexpr int MI = WM / 16;                      // 4 m16 tiles per warp
constexpr int NJ = WN / 8;                       // 4 n8 tiles per warp
constexpr int STAGES = 3;
constexpr int KCH = BK / 8;                      // 4 k chunks of 8 halves
constexpr int NCH = BN / 8;                      // 16 n chunks of 8 halves
constexpr int ASZ = BM * BK;                     // halves per A stage (8 KB)
constexpr int BSZ = BK * BN;                     // halves per B stage (8 KB)
constexpr int SMEM_BYTES = STAGES * (ASZ + BSZ) * static_cast<int>(sizeof(__half));
constexpr int BLOCKS_PER_SM = 2;

// A stage is [m][k] (32 halves per row); the 16-byte chunk index is XOR swizzled
// by (m>>1)&3 so a warp's 4 chunks x 8 rows and the 8 rows of one ldmatrix
// wavefront each cover all 8 bank groups exactly once.
__device__ __forceinline__ int a_off(int m, int kc) {
    return m * BK + ((kc ^ ((m >> 1) & 3)) << 3);
}

// B stage is [k][n] (128 halves per row); the chunk index is XOR swizzled by k&7.
__device__ __forceinline__ int b_off(int k, int nc) {
    return k * BN + ((nc ^ (k & 7)) << 3);
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// x4 non-transposed: four 8x8 tiles, one row address per lane (0-7 tile0, ...).
__device__ __forceinline__ void ldm_x4(uint32_t* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldm_x4_t(uint32_t* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Streaming store: C is written once and never re-read, keep it out of L2's way.
__device__ __forceinline__ void st_cs2(float* p, float x, float y) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(x), "f"(y) : "memory");
}

// Stage one K-slice of A and B with 16-byte cp.async; out-of-range chunks are
// zero-filled so no load ever leaves the tensors. Consecutive threads read
// consecutive 16-byte chunks of one row (sector-coalesced) and the swizzled shared
// addresses keep the async stores at 4 wavefronts.
__device__ __forceinline__ void async_load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                                __half* As, __half* Bs, int bm, int bn, int k0,
                                                int M, int N, int K, int tid) {
    constexpr int ACHUNKS = BM * KCH;   // 512
    constexpr int BCHUNKS = BK * NCH;   // 512
    #pragma unroll
    for (int e = tid; e < ACHUNKS; e += THREADS) {
        const int r = e >> 2, kc = e & 3;
        const int gr = bm + r, gc = k0 + (kc << 3);
        const bool ok = (gr < M) && (gc < K);
        __pipeline_memcpy_async(As + a_off(r, kc),
                                ok ? (A + static_cast<std::size_t>(gr) * K + gc) : A,
                                16, ok ? 0 : 16);
    }
    #pragma unroll
    for (int e = tid; e < BCHUNKS; e += THREADS) {
        const int k = e >> 4, nc = e & 15;
        const int gr = k0 + k, gc = bn + (nc << 3);
        const bool ok = (gr < K) && (gc < N);
        __pipeline_memcpy_async(Bs + b_off(k, nc),
                                ok ? (B + static_cast<std::size_t>(gr) * N + gc) : B,
                                16, ok ? 0 : 16);
    }
}

// One BK-wide K step for this warp: 4 ldmatrix.x4 for A, 2 ldmatrix.x4.trans for
// B (each pair covers two n8 tiles), then 16 mma.m16n8k16 per kk slice.
__device__ __forceinline__ void mma_stage(const __half* As, const __half* Bs, int m0, int n0, int lane,
                                         float (&acc)[MI][NJ][4]) {
    const int arow = m0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int brow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int kc_a = lane >> 4;                       // k chunk 0 or 1
    const int nbase = (n0 >> 3) + (lane >> 4);        // n chunk 0 or 1
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
        uint32_t a[MI][4];
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            ldm_x4(a[i], As + a_off(arow + i * 16, kk / 8 + kc_a));
        uint32_t b[NJ / 2][4];
        #pragma unroll
        for (int p = 0; p < NJ / 2; ++p)
            ldm_x4_t(b[p], Bs + b_off(kk + brow, nbase + 2 * p));
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            #pragma unroll
            for (int j = 0; j < NJ; ++j)
                mma16816(acc[i][j], a[i], b[j >> 1] + (j & 1) * 2);
    }
}
}  // namespace gemm_tile

__global__ void __launch_bounds__(gemm_tile::THREADS, gemm_tile::BLOCKS_PER_SM)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
            int M, int N, int K) {
    using namespace gemm_tile;
    extern __shared__ __align__(128) char smem[];
    __half* As = reinterpret_cast<__half*>(smem);
    __half* Bs = As + STAGES * ASZ;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;
    const int m0 = wm * WM, n0 = wn * WN;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    float acc[MI][NJ][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
            #pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

    // 16-byte cp.async needs 16-byte aligned source rows: K and N multiples of 8
    // plus aligned base pointers. Otherwise fall back to scalar fills.
    const bool fast = ((K & 7) == 0) && ((N & 7) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(A) & 15u) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(B) & 15u) == 0);

    if (fast) {
        #pragma unroll
        for (int p = 0; p < STAGES - 1; ++p) {
            async_load_stage(A, B, As + p * ASZ, Bs + p * BSZ, bm, bn, p * BK, M, N, K, tid);
            __pipeline_commit();
        }
        int stage = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            __pipeline_wait_prior(STAGES - 2);
            __syncthreads();
            int nxt = stage + STAGES - 1;
            if (nxt >= STAGES) nxt -= STAGES;
            async_load_stage(A, B, As + nxt * ASZ, Bs + nxt * BSZ, bm, bn,
                             k0 + (STAGES - 1) * BK, M, N, K, tid);
            __pipeline_commit();
            mma_stage(As + stage * ASZ, Bs + stage * BSZ, m0, n0, lane, acc);
            if (++stage == STAGES) stage = 0;
        }
        __pipeline_wait_prior(0);
    } else {
        const __half zero = __float2half(0.0f);
        for (int k0 = 0; k0 < K; k0 += BK) {
            __syncthreads();
            for (int e = tid; e < BM * BK; e += THREADS) {
                const int r = e / BK, c = e % BK, gr = bm + r, gc = k0 + c;
                As[a_off(r, c >> 3) + (c & 7)] =
                    (gr < M && gc < K) ? A[static_cast<std::size_t>(gr) * K + gc] : zero;
            }
            for (int e = tid; e < BK * BN; e += THREADS) {
                const int k = e / BN, n = e % BN, gr = k0 + k, gc = bn + n;
                Bs[b_off(k, n >> 3) + (n & 7)] =
                    (gr < K && gc < N) ? B[static_cast<std::size_t>(gr) * N + gc] : zero;
            }
            __syncthreads();
            mma_stage(As, Bs, m0, n0, lane, acc);
        }
    }

    // Direct register -> global epilogue. Thread t owns C rows (lane/4, lane/4+8)
    // and the 2 adjacent columns (lane%4)*2 of every 16x8 fragment. Row and column
    // are bounds-checked, so partial tiles write each element exactly once.
    const int rl = lane >> 2;
    const int cl = (lane & 3) << 1;
    const bool cvec = ((N & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(C) & 7u) == 0);
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int r0 = bm + m0 + i * 16;
        const int ra = r0 + rl, rb = ra + 8;
        const bool ok_a = ra < M, ok_b = rb < M;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int ca = bn + n0 + j * 8 + cl;
            if (cvec && ca + 1 < N) {
                if (ok_a)
                    st_cs2(C + static_cast<std::size_t>(ra) * N + ca, acc[i][j][0], acc[i][j][1]);
                if (ok_b)
                    st_cs2(C + static_cast<std::size_t>(rb) * N + ca, acc[i][j][2], acc[i][j][3]);
            } else {
                if (ok_a) {
                    if (ca < N) C[static_cast<std::size_t>(ra) * N + ca] = acc[i][j][0];
                    if (ca + 1 < N) C[static_cast<std::size_t>(ra) * N + ca + 1] = acc[i][j][1];
                }
                if (ok_b) {
                    if (ca < N) C[static_cast<std::size_t>(rb) * N + ca] = acc[i][j][2];
                    if (ca + 1 < N) C[static_cast<std::size_t>(rb) * N + ca + 1] = acc[i][j][3];
                }
            }
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    using namespace gemm_tile;
    static bool smem_ready = false;
    if (!smem_ready) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        smem_ready = true;
    }
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, 1);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
}
