#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 64, THREADS = 256;
constexpr int STAGES = 2;                       // 2-stage cp.async pipeline, 48 KB per stage (96 KB dynamic smem)
constexpr int G = 142;                          // persistent blocks, one per SM
constexpr int TILES_N = N / BN;                 // 4
constexpr int TILES = (M / BM) * TILES_N;       // 32 output tiles
constexpr int KU = K / BK;                      // k-units per tile: 4096
constexpr int TOT = TILES * KU;                 // total k-units, tile-major: 131072
constexpr int SEGMAX = 6;                       // max blocks overlapping one tile (4096/923 + 2)
constexpr int TILE_ELEMS = BM * BN;
constexpr int RED_F4 = TILE_ELEMS / 4 / THREADS;  // float4 outputs per thread in the reduction (32)
constexpr int RED_U = 2;                        // reduction unroll
constexpr size_t SMEM_BYTES = (size_t)STAGES * (BM * BK + BK * BN) * sizeof(__half);
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape");
static_assert(SMEM_BYTES <= 101376, "smem");
static_assert(RED_F4 % RED_U == 0, "reduction unroll");
}  // namespace gemm_cfg

// Per-(segment slot, tile) partial tiles and per-tile arrival counters (counter resets itself).
__device__ float g_ws[(size_t)gemm_cfg::SEGMAX * gemm_cfg::TILES * gemm_cfg::TILE_ELEMS];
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

// First k-unit of block b in the tile-major unit space [0, TOT).
__device__ __forceinline__ int unit_lo(int b) { return (b * gemm_cfg::TOT) / gemm_cfg::G; }
// Block owning global k-unit u.
__device__ __forceinline__ int unit_block(int u) {
    int b = (u * gemm_cfg::G) / gemm_cfg::TOT;
    while (b > 0 && unit_lo(b) > u) --b;
    while (b < gemm_cfg::G - 1 && unit_lo(b + 1) <= u) ++b;
    return b;
}

// C = A*B. Stream-K style: 142 persistent blocks each take a contiguous range of the
// (tile, k-unit) space, so work is balanced across SMs. A block covers at most two tile segments.
// Each segment writes its partial tile to slot (block - first block of tile); one atomic per
// segment elects the last arriver, which sums the tile's partials in fixed order and writes C.
__global__ void __launch_bounds__(gemm_cfg::THREADS, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                                   float* __restrict__ C) {
    using namespace gemm_cfg;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As_base = reinterpret_cast<__half*>(smem_raw);   // As[s] = As_base + s*BM*BK (128 B rows)
    __half* Bs_base = As_base + STAGES * BM * BK;            // Bs[s] = Bs_base + s*BK*BN (512 B rows)

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 4, wn = warp % 4;  // 2x4 warps, each 64x64 of the 128x256 tile
    const int b = blockIdx.x;
    const int ulo = unit_lo(b), uhi = unit_lo(b + 1);
    const int lmi = lane >> 3;

    for (int t = ulo / KU; t <= (uhi - 1) / KU; ++t) {
        const int tbase = t * KU;
        const int g0 = max(ulo, tbase), g1 = min(uhi, tbase + KU);
        const int kbeg = g0 - tbase, nk = g1 - g0;
        const int bfirst = unit_block(tbase), blast = unit_block(tbase + KU - 1);
        const int slot = b - bfirst, nseg = blast - bfirst + 1;
        const int bm = (t / TILES_N) * BM, bn = (t % TILES_N) * BN;

        float acc[4][8][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

        __syncthreads();  // previous segment's smem reads and flag are finished

        auto load_stage = [&](int buf, int ku) {
            const int k0 = ku * BK;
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

        load_stage(0, kbeg);
        cp_commit();
        for (int kt = 0; kt < nk; ++kt) {
            cp_wait<0>();            // tile kt has landed
            __syncthreads();         // visible to all; buffer (kt+1)&1 was consumed at kt-1
            if (kt + 1 < nk) load_stage((kt + 1) & 1, kbeg + kt + 1);
            cp_commit();

            const __half* as = As_base + (kt & 1) * BM * BK;
            const __half* bs = Bs_base + (kt & 1) * BK * BN;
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
                unsigned b_frag[8][2];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int k = ks + (lmi & 1) * 8 + (lane & 7);
                    const int n = wn * 64 + p * 16 + (lmi >> 1) * 8;
                    const int pch = (n >> 3) ^ (k & 7);
                    unsigned tr[4];
                    ldmatrix_x4_trans(tr, smem_u32(bs + k * BN + pch * 8));
                    b_frag[2 * p][0] = tr[0];
                    b_frag[2 * p][1] = tr[1];
                    b_frag[2 * p + 1][0] = tr[2];
                    b_frag[2 * p + 1][1] = tr[3];
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    #pragma unroll
                    for (int nj = 0; nj < 8; ++nj) mma16816(acc[mi][nj], a[mi], b_frag[nj][0], b_frag[nj][1]);
            }
        }
        cp_wait<0>();

        // Write this segment's partial tile (tile-local row-major, ldm = BN) as float2 pairs.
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
        __syncthreads();  // all warps done with mainloop smem
        int* s_last = reinterpret_cast<int*>(As_base);
        if (tid == 0) {
            const unsigned int prev = atomicAdd(&g_cnt[t], 1u);
            *s_last = (prev == static_cast<unsigned>(nseg - 1));
        }
        __syncthreads();
        if (!*s_last) continue;
        __threadfence();

        // Last arriver: sum the tile's nseg partials in slot order and write C.
        #pragma unroll
        for (int it = 0; it < RED_F4; it += RED_U) {
            float4 v[SEGMAX][RED_U];
            #pragma unroll
            for (int s = 0; s < SEGMAX; ++s) {
                #pragma unroll
                for (int u = 0; u < RED_U; ++u) {
                    v[s][u] = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (s < nseg) {
                        const float4* src = reinterpret_cast<const float4*>(g_ws + ((size_t)s * TILES + t) * TILE_ELEMS);
                        v[s][u] = __ldcg(src + tid + (it + u) * THREADS);
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < RED_U; ++u) {
                float4 s4 = v[0][u];
                #pragma unroll
                for (int s = 1; s < SEGMAX; ++s) {
                    if (s < nseg) {
                        s4.x += v[s][u].x; s4.y += v[s][u].y; s4.z += v[s][u].z; s4.w += v[s][u].w;
                    }
                }
                const int q = tid + (it + u) * THREADS;
                const int r = q / (BN / 4), c4 = q % (BN / 4);
                *reinterpret_cast<float4*>(C + static_cast<std::size_t>(bm + r) * N + bn + c4 * 4) = s4;
            }
        }
        if (tid == 0) g_cnt[t] = 0u;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    gemm_kernel<<<G, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
