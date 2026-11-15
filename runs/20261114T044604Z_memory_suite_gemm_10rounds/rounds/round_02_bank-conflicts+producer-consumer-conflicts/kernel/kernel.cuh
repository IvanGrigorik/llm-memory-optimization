// FP16 x FP16 -> FP32 GEMM on tensor cores. Only this file is editable.
// Round 2: replaced WMMA with explicit mma.m16n8k16 + ldmatrix, padded the shared
// leading dimensions to 40 / 136 halves so every ldmatrix wavefront touches 32
// distinct banks (round 1's 48 / 144 gave 2-way conflicts), deepened the cp.async
// pipeline from 4 to 5 stages (94.7 KB) so the global loads stay in flight across
// the whole k-loop, and replaced the shared-memory epilogue with direct float2
// register->global stores. Ragged K/N or unaligned pointers keep a synchronous
// scalar-fill path with the same tiling.
// Fix: the vector epilogue now also bounds-checks the column (ca + 1 < N); the
// previous version could store float2 past the end of a row when N was not a
// multiple of the 128-wide tile (e.g. N = 1000 or 260).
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
constexpr int STAGES = 5;
constexpr int LDA = BK + 8;                      // 40 halves = 80 B, 20 banks/row
constexpr int LDB = BN + 8;                      // 136 halves = 272 B, 4 banks/row
constexpr int ASZ = BM * LDA;                    // halves per A stage
constexpr int BSZ = BK * LDB;                    // halves per B stage
constexpr int SMEM_BYTES = STAGES * (ASZ + BSZ) * static_cast<int>(sizeof(__half));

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

// Stage one K-slice of A and B with 16-byte cp.async; out-of-range chunks are
// zero-filled so no load ever leaves the tensors.
__device__ __forceinline__ void async_load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                                __half* As, __half* Bs, int bm, int bn, int k0,
                                                int M, int N, int K, int tid) {
    constexpr int ACHUNKS = BM * (BK / 8);   // 512
    constexpr int BCHUNKS = BK * (BN / 8);   // 512
    #pragma unroll
    for (int e = tid; e < ACHUNKS; e += THREADS) {
        const int r = e >> 2, c = (e & 3) << 3;
        const int gr = bm + r, gc = k0 + c;
        const bool ok = (gr < M) && (gc < K);
        __pipeline_memcpy_async(As + r * LDA + c,
                                ok ? (A + static_cast<std::size_t>(gr) * K + gc) : A,
                                16, ok ? 0 : 16);
    }
    #pragma unroll
    for (int e = tid; e < BCHUNKS; e += THREADS) {
        const int r = e >> 4, c = (e & 15) << 3;
        const int gr = k0 + r, gc = bn + c;
        const bool ok = (gr < K) && (gc < N);
        __pipeline_memcpy_async(Bs + r * LDB + c,
                                ok ? (B + static_cast<std::size_t>(gr) * N + gc) : B,
                                16, ok ? 0 : 16);
    }
}

// One BK-wide K step for this warp: 4 ldmatrix.x4 for A, 2 ldmatrix.x4.trans for
// B (each pair covers two n8 tiles), then 16 mma.m16n8k16.
__device__ __forceinline__ void mma_stage(const __half* As, const __half* Bs, int m0, int n0, int lane,
                                         float (&acc)[MI][NJ][4]) {
    const int arow = m0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int acol = (lane >> 4) * 8;
    const int brow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int bcol = n0 + (lane >> 4) * 8;
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
        uint32_t a[MI][4];
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            ldm_x4(a[i], As + (arow + i * 16) * LDA + kk + acol);
        uint32_t b[NJ / 2][4];
        #pragma unroll
        for (int p = 0; p < NJ / 2; ++p)
            ldm_x4_t(b[p], Bs + (kk + brow) * LDB + bcol + p * 16);
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            #pragma unroll
            for (int j = 0; j < NJ; ++j)
                mma16816(acc[i][j], a[i], b[j >> 1] + (j & 1) * 2);
    }
}
}  // namespace gemm_tile

__global__ void __launch_bounds__(gemm_tile::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                                const __half* __restrict__ B,
                                                                float* __restrict__ C,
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
                As[r * LDA + c] = (gr < M && gc < K) ? A[static_cast<std::size_t>(gr) * K + gc] : zero;
            }
            for (int e = tid; e < BK * BN; e += THREADS) {
                const int r = e / BN, c = e % BN, gr = k0 + r, gc = bn + c;
                Bs[r * LDB + c] = (gr < K && gc < N) ? B[static_cast<std::size_t>(gr) * N + gc] : zero;
            }
            __syncthreads();
            mma_stage(As, Bs, m0, n0, lane, acc);
        }
    }

    // Direct register -> global epilogue. Thread t owns C rows (lane/4, lane/4+8)
    // and the 2 adjacent columns (lane%4)*2 of every 16x8 fragment. Both the row
    // and the column are bounds-checked, so partial tiles write exactly once.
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
                    *reinterpret_cast<float2*>(C + static_cast<std::size_t>(ra) * N + ca) =
                        make_float2(acc[i][j][0], acc[i][j][1]);
                if (ok_b)
                    *reinterpret_cast<float2*>(C + static_cast<std::size_t>(rb) * N + ca) =
                        make_float2(acc[i][j][2], acc[i][j][3]);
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
