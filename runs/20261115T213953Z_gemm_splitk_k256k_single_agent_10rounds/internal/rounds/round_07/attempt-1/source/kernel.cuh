// FP16 x FP16 -> FP32 tensor-core GEMM for the single shape M=N=1024, K=262144.
// 128x256x32 CTA tile, 8 warps (2x4 -> 64x64 warp tile), 3-stage cp.async pipeline,
// padded shared tiles (conflict-free ldmatrix).
// Work split over all SMs while keeping the k-lockstep that gives L2 reuse:
//   blocks 0..127   : 32 output tiles x 4 k-parts of m4 columns, all at the same k
//   blocks 128..N-1 : the remaining tail of k, cut into equal chunks (one per spare SM).
// Tail blocks miss in L2 (they run at a different k), so their chunk is deliberately
// SLOW-factor smaller than m4 to make every block finish at the same time.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>
#include <cstdint>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;             // only shape handled
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;                              // 8 warps
constexpr int WARP_GRID_M = 2, WARP_GRID_N = 4;
constexpr int WARP_M = BM / WARP_GRID_M;                  // 64
constexpr int WARP_N = BN / WARP_GRID_N;                  // 64
constexpr int M_FRAGS = WARP_M / 16;                      // 4
constexpr int N_FRAGS = WARP_N / 16;                      // 4
constexpr int STAGES = 3;
constexpr int PAD = 8;                                    // 80 B / 528 B row strides: 32 banks / 8 rows
constexpr int AS_LD = BK + PAD;                           // 40 halfs
constexpr int BS_LD = BN + PAD;                           // 264 halfs
constexpr int A_STAGE = BM * AS_LD;                       // halfs per A stage
constexpr int B_STAGE = BK * BS_LD;                       // halfs per B stage
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * 2 + 32;
constexpr int AC = BM * (BK / 8) / THREADS;               // A 16B copies per thread (2)
constexpr int BC = BK * (BN / 8) / THREADS;               // B 16B copies per thread (4)
constexpr int COLS_PER_TILE = N / BN;                     // 4 output tiles per row band
constexpr int NTILES = (M / BM) * COLS_PER_TILE;          // 32 output tiles
constexpr int NMAIN = NTILES * 4;                         // 128 lockstep main blocks
constexpr int TILE_ELEMS = BM * BN;                       // 32768 floats
constexpr int MAXPARTS = 6;                               // 4 main + at most 2 tail pieces
constexpr int WS_FLOATS = NTILES * MAXPARTS * TILE_ELEMS;
constexpr double TAIL_SLOW = 1.20;                        // measured extra cost of a tail block
}  // namespace gk

__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NN>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NN));
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ W,
            int m4, int tail_off, int tail_len, int tw) {
    using namespace nvcuda;
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    const uintptr_t base_u = (reinterpret_cast<uintptr_t>(smem_raw) + 31u) & ~uintptr_t(31u);
    __half* const AsBase = reinterpret_cast<__half*>(base_u);
    __half* const BsBase = AsBase + STAGES * A_STAGE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp / WARP_GRID_N;
    const int wn = warp % WARP_GRID_N;
    const int b = blockIdx.x;

    // Shared-side copy destinations (independent of the output tile).
    uint32_t a_s[AC], b_s[BC];
#pragma unroll
    for (int i = 0; i < AC; ++i) {
        const int ia = tid + i * THREADS;
        a_s[i] = static_cast<uint32_t>(__cvta_generic_to_shared(AsBase + (ia >> 2) * AS_LD + (ia & 3) * 8));
    }
#pragma unroll
    for (int i = 0; i < BC; ++i) {
        const int ib = tid + i * THREADS;
        b_s[i] = static_cast<uint32_t>(__cvta_generic_to_shared(BsBase + (ib >> 5) * BS_LD + (ib & 31) * 8));
    }

    const bool main_role = (b < NMAIN);
    int start, end;
    if (main_role) {
        start = 0;
        end = 1;  // single segment
    } else {
        const int j = b - NMAIN;
        start = j * tw;
        end = (j + 1) * tw;
        const int tmax = NTILES * tail_len;
        if (b == (int)gridDim.x - 1) end = tmax;  // last block absorbs the remainder
        if (end > tmax) end = tmax;
    }

    while (start < end) {
        int tile, k_from, k_end, part;
        if (main_role) {
            tile = b & (NTILES - 1);
            part = b >> 5;
            k_from = part * m4;
            k_end = k_from + m4;
            start = 1;
        } else {
            tile = start / tail_len;
            const int off = start - tile * tail_len;
            int len = end - start;
            if (len > tail_len - off) len = tail_len - off;
            k_from = tail_off + off;
            k_end = k_from + len;
            part = 4 + (off == 0 ? 0 : 1);
            start += len;
        }

        const int bm = (tile / COLS_PER_TILE) * BM;
        const int bn = (tile % COLS_PER_TILE) * BN;

        const __half* a_g[AC];
        const __half* b_g[BC];
#pragma unroll
        for (int i = 0; i < AC; ++i) {
            const int ia = tid + i * THREADS;
            a_g[i] = A + static_cast<std::size_t>(bm + (ia >> 2)) * K + (ia & 3) * 8;
        }
#pragma unroll
        for (int i = 0; i < BC; ++i) {
            const int ib = tid + i * THREADS;
            b_g[i] = B + static_cast<std::size_t>(ib >> 5) * N + bn + (ib & 31) * 8;
        }

        const int nt = (k_end - k_from) >> 5;  // k tiles in this segment (>= 1)

#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < nt) {
                const int k0 = k_from + s * BK;
#pragma unroll
                for (int i = 0; i < AC; ++i)
                    cp_async_16(a_s[i] + static_cast<uint32_t>(s * A_STAGE * 2), a_g[i] + k0);
#pragma unroll
                for (int i = 0; i < BC; ++i)
                    cp_async_16(b_s[i] + static_cast<uint32_t>(s * B_STAGE * 2),
                                b_g[i] + static_cast<std::size_t>(k0) * N);
            }
            cp_commit();
        }

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[M_FRAGS][N_FRAGS];
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[M_FRAGS];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[N_FRAGS];

        int stage = 0;
        for (int it = 0; it < nt; ++it) {
            cp_wait<STAGES - 2>();
            __syncthreads();

            const __half* As = AsBase + stage * A_STAGE;
            const __half* Bs = BsBase + stage * B_STAGE;
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
#pragma unroll
                for (int i = 0; i < M_FRAGS; ++i)
                    wmma::load_matrix_sync(af[i], As + (wm * WARP_M + i * 16) * AS_LD + kk * 16, AS_LD);
#pragma unroll
                for (int j = 0; j < N_FRAGS; ++j)
                    wmma::load_matrix_sync(bf[j], Bs + (kk * 16) * BS_LD + wn * WARP_N + j * 16, BS_LD);
#pragma unroll
                for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
                    for (int j = 0; j < N_FRAGS; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
            }

            const int nk = it + STAGES - 1;
            if (nk < nt) {
                const int nstage = (stage == 0) ? (STAGES - 1) : (stage - 1);
                const int k0 = k_from + nk * BK;
#pragma unroll
                for (int i = 0; i < AC; ++i)
                    cp_async_16(a_s[i] + static_cast<uint32_t>(nstage * A_STAGE * 2), a_g[i] + k0);
#pragma unroll
                for (int i = 0; i < BC; ++i)
                    cp_async_16(b_s[i] + static_cast<uint32_t>(nstage * B_STAGE * 2),
                                b_g[i] + static_cast<std::size_t>(k0) * N);
            }
            cp_commit();
            stage = (stage + 1 == STAGES) ? 0 : (stage + 1);
        }

        float* const Wt = W + static_cast<std::size_t>(tile * MAXPARTS + part) * TILE_ELEMS;
#pragma unroll
        for (int i = 0; i < M_FRAGS; ++i)
#pragma unroll
            for (int j = 0; j < N_FRAGS; ++j)
                wmma::store_matrix_sync(Wt + (wm * WARP_M + i * 16) * BN + (wn * WARP_N + j * 16), acc[i][j],
                                        BN, wmma::mem_row_major);
        __syncthreads();  // shared buffers are reused by the next segment
    }
}

// Sum the (zero-initialised) parts of every output tile into C.
__global__ void gemm_reduce_kernel(const float* __restrict__ W, float* __restrict__ C) {
    using namespace gk;
    const int tile = blockIdx.x >> 5;                        // 32 blocks of 256 threads per tile
    const int rem = (blockIdx.x & 31) * 256 + threadIdx.x;   // float4 index inside the tile
    const float* base = W + static_cast<std::size_t>(tile * MAXPARTS) * TILE_ELEMS + rem * 4;
    float4 s = *reinterpret_cast<const float4*>(base);
#pragma unroll
    for (int p = 1; p < MAXPARTS; ++p) {
        const float4 v = *reinterpret_cast<const float4*>(base + static_cast<std::size_t>(p) * TILE_ELEMS);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    const int m = (tile / COLS_PER_TILE) * BM + (rem >> 6);
    const int n = (tile % COLS_PER_TILE) * BN + (rem & 63) * 4;
    *reinterpret_cast<float4*>(C + static_cast<std::size_t>(m) * N + n) = s;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static float* ws = nullptr;
    static int nblk = 0, m4 = 0, tail_off = 0, tail_len = 0, tw = 0;
    if (!ws) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        cudaMalloc(&ws, sizeof(float) * WS_FLOATS);
        cudaMemset(ws, 0, sizeof(float) * WS_FLOATS);  // unused parts stay zero forever
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        if (sms < NMAIN) sms = NMAIN;
        if (sms > 4 * NMAIN) sms = 4 * NMAIN;
        nblk = sms;
        const int ntail = nblk - NMAIN;
        if (ntail > 0) {
            // main and tail blocks must finish together: m4 = tail_chunk * TAIL_SLOW
            m4 = (int)((double)K / (4.0 + (double)ntail / (NTILES * TAIL_SLOW)));
            m4 = (m4 / BK) * BK;
            tail_off = 4 * m4;
            tail_len = K - tail_off;
            tw = (int)((double)NTILES * tail_len / ntail);
            tw = (tw / BK) * BK;
        } else {
            m4 = K / 4;
            tail_off = K;
            tail_len = 0;
            tw = 1;
        }
    }
    gemm_kernel<<<nblk, THREADS, SMEM_BYTES, stream>>>(A, B, ws, m4, tail_off, tail_len, tw);
    gemm_reduce_kernel<<<NTILES * 32, 256, 0, stream>>>(ws, C);
}
