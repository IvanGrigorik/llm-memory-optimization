#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 64, THREADS = 256;
constexpr int STAGES = 3;                  // 3-stage cp.async ring, 32 KB per stage (96 KB dynamic smem)
constexpr int SPLIT = 2;                   // split-K factor: 64 tiles x 2 splits = 128 blocks
constexpr int KS = K / SPLIT;
constexpr int NK = KS / BK;
constexpr int TILES = (M / BM) * (N / BN);
constexpr int TILE_ELEMS = BM * BN;
constexpr int RED_F4 = TILE_ELEMS / 4 / THREADS;  // float4 outputs per thread in the reduction (16)
constexpr int RED_U = 4;                          // reduction unroll: 8 float4 loads in flight per thread
constexpr size_t SMEM_BYTES = (size_t)STAGES * (BM * BK + BK * BN) * sizeof(__half);
static_assert(KS % BK == 0 && M % BM == 0 && N % BN == 0, "shape");
static_assert(SMEM_BYTES <= 101376, "smem");
static_assert(RED_F4 % RED_U == 0, "reduction unroll");
}  // namespace gemm_cfg

// Per-split partial tiles and per-tile arrival counters (the counter resets itself).
__device__ float g_ws[(size_t)gemm_cfg::SPLIT * gemm_cfg::TILES * gemm_cfg::TILE_ELEMS];
__device__ unsigned int g_cnt[gemm_cfg::TILES];

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(smem)), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldmatrix_x4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// C = A*B. Split-K over blockIdx.z. Block tile 128x128, 8 warps of 64x32 each.
// BK=64 with a 3-stage cp.async ring (wait_group<1>, two k-tiles in flight during compute).
// XOR-swizzled 128-B (A) and 256-B (B) rows keep ldmatrix conflict-free.
// Cross-block exchange: each split writes its partial tile, one atomic per block elects the
// last arriver, which reduces the partials with unrolled float4 loads and writes C.
__global__ void __launch_bounds__(gemm_cfg::THREADS, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                                   float* __restrict__ C) {
    using namespace gemm_cfg;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As_base = reinterpret_cast<__half*>(smem_raw);   // As[s] = As_base + s*BM*BK (128 B rows)
    __half* Bs_base = As_base + STAGES * BM * BK;            // Bs[s] = Bs_base + s*BK*BN (256 B rows)

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 4, wn = warp % 4;  // 2x4 warps, each 64x32 of the 128x128 tile
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const int split = blockIdx.z;
    const int tile = blockIdx.y * (N / BN) + blockIdx.x;
    const int kbase = split * KS;

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    auto load_stage = [&](int buf, int k0) {
        __half* as = As_base + buf * BM * BK;
        __half* bs = Bs_base + buf * BK * BN;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {  // A: 128 rows x 8 chunks
            const int e = tid + i * THREADS;
            const int r = e >> 3, ch = e & 7;
            const int pch = ch ^ (r & 7);
            cp_async16(as + r * BK + pch * 8, A + static_cast<std::size_t>(bm + r) * K + k0 + ch * 8);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {  // B: 64 rows x 16 chunks
            const int e = tid + i * THREADS;
            const int r = e >> 4, ch = e & 15;
            const int pch = ch ^ (r & 7);
            cp_async16(bs + r * BN + pch * 8, B + static_cast<std::size_t>(k0 + r) * N + bn + ch * 8);
        }
    };

    // Prologue: two k-tiles in flight.
    load_stage(0, kbase);
    cp_commit();
    load_stage(1, kbase + BK);
    cp_commit();

    const int lmi = lane >> 3;
    int cur = 0, pf = 2;
    for (int kt = 0; kt < NK; ++kt) {
        cp_wait<1>();            // tile kt has landed; kt+1 may still be in flight
        __syncthreads();         // visible to all; buffer pf was consumed at kt-1
        if (kt + 2 < NK) load_stage(pf, kbase + (kt + 2) * BK);
        cp_commit();

        const __half* as = As_base + cur * BM * BK;
        const __half* bs = Bs_base + cur * BK * BN;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            unsigned a[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r = wm * 64 + mi * 16 + (lmi & 1) * 8 + (lane & 7);
                const int ch = (ks >> 3) + (lmi >> 1);
                const int pch = ch ^ (r & 7);
                ldmatrix_x4(a[mi], smem_u32(as + r * BK + pch * 8));
            }
            unsigned b[4][2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int k = ks + (lmi & 1) * 8 + (lane & 7);
                const int n = wn * 32 + p * 16 + (lmi >> 1) * 8;
                const int pch = (n >> 3) ^ (k & 7);
                unsigned t[4];
                ldmatrix_x4_trans(t, smem_u32(bs + k * BN + pch * 8));
                b[2 * p][0] = t[0];
                b[2 * p][1] = t[1];
                b[2 * p + 1][0] = t[2];
                b[2 * p + 1][1] = t[3];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) mma16816(acc[mi][nj], a[mi], b[nj][0], b[nj][1]);
        }
        cur = (cur == STAGES - 1) ? 0 : cur + 1;
        pf = (pf == STAGES - 1) ? 0 : pf + 1;
    }
    cp_wait<0>();

    // Write this split's partial tile (tile-local row-major, ldm = BN) as float2 pairs.
    float* ws_tile = g_ws + ((size_t)split * TILES + tile) * TILE_ELEMS;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int row = wm * 64 + mi * 16 + (lane >> 2);
            const int col = wn * 32 + nj * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(ws_tile + row * BN + col) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
            *reinterpret_cast<float2*>(ws_tile + (row + 8) * BN + col) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
        }

    __threadfence();
    __syncthreads();  // all warps done with the mainloop smem
    int* s_last = reinterpret_cast<int*>(As_base);
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_cnt[tile], 1u);
        *s_last = (prev == SPLIT - 1);
    }
    __syncthreads();
    if (!*s_last) return;
    __threadfence();

    // Last arriver: reduce all split partials for this tile and write C.
    #pragma unroll
    for (int it = 0; it < RED_F4; it += RED_U) {
        float4 v[SPLIT][RED_U];
        #pragma unroll
        for (int s = 0; s < SPLIT; ++s) {
            const float4* src = reinterpret_cast<const float4*>(g_ws + ((size_t)s * TILES + tile) * TILE_ELEMS);
            #pragma unroll
            for (int u = 0; u < RED_U; ++u)
                v[s][u] = __ldcg(src + tid + (it + u) * THREADS);
        }
        #pragma unroll
        for (int u = 0; u < RED_U; ++u) {
            float4 s4 = v[0][u];
            #pragma unroll
            for (int s = 1; s < SPLIT; ++s) {
                s4.x += v[s][u].x; s4.y += v[s][u].y; s4.z += v[s][u].z; s4.w += v[s][u].w;
            }
            const int q = tid + (it + u) * THREADS;
            const int r = q / (BN / 4), c4 = q % (BN / 4);
            *reinterpret_cast<float4*>(C + static_cast<std::size_t>(bm + r) * N + bn + c4 * 4) = s4;
        }
    }
    if (tid == 0) g_cnt[tile] = 0u;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
