#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 64, THREADS = 256;
constexpr int STAGES = 2;                    // 2-stage cp.async ring, 48 KB per stage
constexpr int GRID = 142;                    // persistent blocks, one per SM
constexpr int TILES = (M / BM) * (N / BN);   // 32 output tiles
constexpr int KT = K / BK;                   // k-units per tile: 4096
constexpr int TOTAL = TILES * KT;            // total k-units: 131072
constexpr int MAXSEG = 8;                    // max contributing blocks per tile (6 needed)
constexpr int TILE_ELEMS = BM * BN;
constexpr int RED_F4 = TILE_ELEMS / 4 / THREADS;  // float4 outputs per thread (32)
constexpr int RED_U = 4;
constexpr size_t SMEM_BYTES = (size_t)STAGES * (BM * BK + BK * BN) * sizeof(__half);
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape");
static_assert(SMEM_BYTES + 16 <= 101376, "smem");
static_assert(RED_F4 % RED_U == 0, "reduction unroll");
}  // namespace gemm_cfg

// Partial tiles per contributing slot, and per-tile arrival counters (self-resetting).
__device__ float g_ws[(size_t)gemm_cfg::MAXSEG * gemm_cfg::TILES * gemm_cfg::TILE_ELEMS];
__device__ unsigned int g_cnt[gemm_cfg::TILES];

__device__ __forceinline__ int unit_begin(int b) { return (b * gemm_cfg::TOTAL) / gemm_cfg::GRID; }

// Block that owns k-unit u (largest b with unit_begin(b) <= u).
__device__ int block_of_unit(int u) {
    int b = (int)(((long long)u * gemm_cfg::GRID) / gemm_cfg::TOTAL);
    if (b >= gemm_cfg::GRID) b = gemm_cfg::GRID - 1;
    while (b > 0 && unit_begin(b) > u) --b;
    while (b + 1 < gemm_cfg::GRID && unit_begin(b + 1) <= u) ++b;
    return b;
}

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

// Stream-K style: each block takes a contiguous range of ~923 BK=64 k-units over the
// (tile, k) space, so all 142 SMs are busy. A tile's partial segments go to slots; the
// last-arriving contributor sums them in slot order and writes C (no spin-waits).
// Prefetch of the next k-unit (even across a tile boundary) is issued inside the first k16
// step, keeping one tile in flight during the MMAs.
__global__ void __launch_bounds__(gemm_cfg::THREADS, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                                   float* __restrict__ C) {
    using namespace gemm_cfg;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __shared__ int s_last;
    __half* As_base = reinterpret_cast<__half*>(smem_raw);
    __half* Bs_base = As_base + STAGES * BM * BK;

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 4, wn = warp % 4;  // 2x4 warps, each 64x64 of the 128x256 tile
    const int blk = blockIdx.x;
    const int ub = unit_begin(blk), ue = unit_begin(blk + 1);

    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    auto load_unit = [&](int buf, int g) {
        const int t = g / KT, kk = g - t * KT;
        const int bm = (t / (N / BN)) * BM, bn = (t % (N / BN)) * BN;
        const int k0 = kk * BK;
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
        for (int i = 0; i < 8; ++i) {  // B: 64 rows x 32 chunks
            const int e = tid + i * THREADS;
            const int r = e >> 5, ch = e & 31;
            const int pch = ch ^ (r & 7);
            cp_async16(bs + r * BN + pch * 8, B + static_cast<std::size_t>(k0 + r) * N + bn + ch * 8);
        }
    };

    // Finish the current segment of tile t: write partial, elect last arriver, reduce, write C.
    auto finish = [&](int t) {
        const int t0 = t * KT;
        const int b0 = block_of_unit(t0), b1 = block_of_unit(t0 + KT - 1);
        const int nseg = b1 - b0 + 1, slot = blk - b0;
        const int tm = t / (N / BN), tn = t % (N / BN);
        float* ws_tile = g_ws + ((size_t)slot * TILES + t) * TILE_ELEMS;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 8; ++nj) {
                const int row = wm * 64 + mi * 16 + (lane >> 2);
                const int col = wn * 64 + nj * 8 + (lane & 3) * 2;
                *reinterpret_cast<float2*>(ws_tile + row * BN + col) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
                *reinterpret_cast<float2*>(ws_tile + (row + 8) * BN + col) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
            }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned int prev = atomicAdd(&g_cnt[t], 1u);
            s_last = (prev == (unsigned int)(nseg - 1));
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        #pragma unroll 1
        for (int it = 0; it < RED_F4; it += RED_U) {
            float4 v[MAXSEG][RED_U];
            #pragma unroll
            for (int s = 0; s < MAXSEG; ++s) {
                const float4* src = reinterpret_cast<const float4*>(g_ws + ((size_t)s * TILES + t) * TILE_ELEMS);
                #pragma unroll
                for (int u = 0; u < RED_U; ++u)
                    v[s][u] = (s < nseg) ? __ldcg(src + tid + (it + u) * THREADS) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            #pragma unroll
            for (int u = 0; u < RED_U; ++u) {
                float4 s4 = v[0][u];
                #pragma unroll
                for (int s = 1; s < MAXSEG; ++s) {
                    s4.x += v[s][u].x; s4.y += v[s][u].y; s4.z += v[s][u].z; s4.w += v[s][u].w;
                }
                const int q = tid + (it + u) * THREADS;
                const int r = q / (BN / 4), c4 = q % (BN / 4);
                *reinterpret_cast<float4*>(C + static_cast<std::size_t>(tm * BM + r) * N + tn * BN + c4 * 4) = s4;
            }
        }
        if (tid == 0) g_cnt[t] = 0u;
    };

    load_unit(0, ub);
    cp_commit();

    const int lmi = lane >> 3;
    for (int g = ub; g < ue; ++g) {
        const int it = g - ub;
        cp_wait<0>();     // unit g has landed
        __syncthreads();  // visible to all; buffer (it+1)&1 was consumed at it-1

        const __half* as = As_base + (it & 1) * BM * BK;
        const __half* bs = Bs_base + (it & 1) * BK * BN;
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
            unsigned b[8][2];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k = ks + (lmi & 1) * 8 + (lane & 7);
                const int n = wn * 64 + p * 16 + (lmi >> 1) * 8;
                const int pch = (n >> 3) ^ (k & 7);
                unsigned t[4];
                ldmatrix_x4_trans(t, smem_u32(bs + k * BN + pch * 8));
                b[2 * p][0] = t[0];
                b[2 * p][1] = t[1];
                b[2 * p + 1][0] = t[2];
                b[2 * p + 1][1] = t[3];
            }
            if (ks == 0) {  // prefetch next k-unit while this step's MMAs run
                if (g + 1 < ue) load_unit((it + 1) & 1, g + 1);
                cp_commit();
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 8; ++nj) mma16816(acc[mi][nj], a[mi], b[nj][0], b[nj][1]);
        }

        const int t = g / KT;
        if (g + 1 == ue || (g + 1) / KT != t) {  // segment of tile t ends here
            finish(t);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
        }
    }
    cp_wait<0>();
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    gemm_kernel<<<GRID, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
