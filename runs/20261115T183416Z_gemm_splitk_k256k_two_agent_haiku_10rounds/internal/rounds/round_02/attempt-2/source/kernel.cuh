#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_cfg {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 32, THREADS = 256;
constexpr int STAGES = 3;                  // cp.async pipeline depth (3 x 16 KB = 48 KB per block)
constexpr int SPLIT = 16;                  // split-K factor
constexpr int KS = K / SPLIT;              // K elements per split
constexpr int NK = KS / BK;                // k-chunks per block
constexpr int TILES = (M / BM) * (N / BN);
constexpr int TILE_ELEMS = BM * BN;
static_assert(KS % BK == 0 && M % BM == 0 && N % BN == 0, "shape");
}  // namespace gemm_cfg

// Per-split partial tiles and per-tile arrival counters (the counter resets itself).
__device__ float g_ws[(size_t)gemm_cfg::SPLIT * gemm_cfg::TILES * gemm_cfg::TILE_ELEMS];
__device__ unsigned int g_cnt[gemm_cfg::TILES];

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// C = A*B. Split-K over blockIdx.z. 3-stage cp.async pipeline, XOR-swizzled shared tiles
// (conflict-free ldmatrix), mma.sync m16n8k16 FP16->FP32. Each split writes its partial tile;
// the last-arriving split block reduces the partials in fixed order and writes C.
__global__ void __launch_bounds__(gemm_cfg::THREADS, 2) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                                   float* __restrict__ C) {
    using namespace gemm_cfg;
    // As: row = 64 B (32 halves), 16B chunk index XOR-swizzled by (row>>1)&3.
    // Bs: row = 256 B (128 halves), 16B chunk index XOR-swizzled by (k&7).
    // Total 48 KB exactly (the static-smem cap); the last-arrival flag reuses As after the mainloop.
    __shared__ __align__(128) __half As[STAGES][BM * BK];
    __shared__ __align__(128) __half Bs[STAGES][BK * BN];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 4, wn = warp % 4;  // 2x4 warps, each 64x32 of the tile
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
        #pragma unroll
        for (int e = tid; e < BM * (BK / 8); e += THREADS) {
            const int r = e >> 2, ch = e & 3;
            const int pch = ch ^ ((r >> 1) & 3);
            cp_async16(&As[buf][r * BK + pch * 8], A + static_cast<std::size_t>(bm + r) * K + k0 + ch * 8);
        }
        #pragma unroll
        for (int e = tid; e < BK * (BN / 8); e += THREADS) {
            const int r = e >> 4, ch = e & 15;
            const int pch = ch ^ (r & 7);
            cp_async16(&Bs[buf][r * BN + pch * 8], B + static_cast<std::size_t>(k0 + r) * N + bn + ch * 8);
        }
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, kbase + s * BK);
        cp_commit();
    }

    const int lmi = lane >> 3;  // ldmatrix matrix index handled by this lane group
    for (int kt = 0; kt < NK; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();  // tile kt visible; buffer (kt-1)%STAGES fully consumed
        if (kt + STAGES - 1 < NK) load_stage((kt + STAGES - 1) % STAGES, kbase + (kt + STAGES - 1) * BK);
        cp_commit();

        const int buf = kt % STAGES;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            unsigned a[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r = wm * 64 + mi * 16 + (lmi & 1) * 8 + (lane & 7);
                const int ch = (ks >> 3) + (lmi >> 1);
                const int pch = ch ^ ((r >> 1) & 3);
                ldmatrix_x4(a[mi], smem_u32(&As[buf][r * BK + pch * 8]));
            }
            unsigned b[4][2];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int k = ks + (lmi & 1) * 8 + (lane & 7);
                const int n = wn * 32 + p * 16 + (lmi >> 1) * 8;
                const int pch = (n >> 3) ^ (k & 7);
                unsigned t[4];
                ldmatrix_x4_trans(t, smem_u32(&Bs[buf][k * BN + pch * 8]));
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
    int* s_last = reinterpret_cast<int*>(&As[0][0]);
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_cnt[tile], 1u);
        *s_last = (prev == SPLIT - 1);
    }
    __syncthreads();
    if (!*s_last) return;
    __threadfence();

    // Last arriver: reduce all split partials for this tile and write C.
    for (int q = tid; q < TILE_ELEMS / 4; q += THREADS) {
        float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int s = 0; s < SPLIT; ++s) {
            const float4 v = __ldcg(reinterpret_cast<const float4*>(
                g_ws + ((size_t)s * TILES + tile) * TILE_ELEMS + q * 4));
            s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
        }
        const int r = q / (BN / 4), c4 = q % (BN / 4);
        *reinterpret_cast<float4*>(C + static_cast<std::size_t>(bm + r) * N + bn + c4 * 4) = s4;
    }
    if (tid == 0) g_cnt[tile] = 0u;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
