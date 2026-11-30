
// W4A16 GEMM, v10: tensor cores. Weights are dequantized on the fly into shared FP16 in
// [n][k] order, x is staged as shared FP16 in [m][k] order, and each warp runs
// mma.sync.m16n8k16.row.col.f32.f16.f16.f32 on 2x4 (m16 x n8) tiles = 32 fp32 accumulators.
// 4 warps per block -> 64x64 block tile, BK=32 stages, pipelined global prefetch, direct
// FP16 store (no split-K, no scratch buffer).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

constexpr int BN     = 64;
constexpr int BK     = 32;
constexpr int NTHR   = 128;
constexpr int SROW   = 40;   // halves per shared row (BK + 8 pad; keeps 16B row alignment)
constexpr int BPSM   = 6;

__global__ void w4a16_repack_kernel(const unsigned int* __restrict__ q,
                                    const __half* __restrict__ s,
                                    unsigned int* __restrict__ pw,
                                    __half* __restrict__ ps,
                                    int n, int k) {
    const int nw = k / 8;
    const int ng = k / W4_GROUP;
    const int nt = n * nw;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nt; i += gridDim.x * blockDim.x) {
        const int col = i / nw, w = i - col * nw;
        const int tile = col / BN, lane = col - tile * BN;
        const size_t dst = ((size_t)tile * nw + w) * BN + lane;
        if (dst < (size_t)n * nw) pw[dst] = q[i];
    }
    const int nt2 = n * ng;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nt2; i += gridDim.x * blockDim.x) {
        const int col = i / ng, g = i - col * ng;
        const int tile = col / BN, lane = col - tile * BN;
        const size_t dst = ((size_t)tile * ng + g) * BN + lane;
        if (dst < (size_t)n * ng) ps[dst] = s[i];
    }
}

__global__ void __launch_bounds__(NTHR, BPSM)
w4a16_gemm_kernel(const __half* __restrict__ x,
                  const unsigned int* __restrict__ packed_w,
                  const __half* __restrict__ packed_s,
                  __half* __restrict__ y,
                  int m, int n, int k) {
    __shared__ __align__(16) __half sA[64][SROW];   // [m][k] fp16
    __shared__ __align__(16) __half sB[64][SROW];   // [col][k] fp16 dequantized

    const int col0 = blockIdx.x * BN;
    const int nw   = k >> 3;
    const int ng   = k / W4_GROUP;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rbase = (warp >> 1) * 32;
    const int cbase = (warp & 1) * 32;
    const int lr = lane >> 2;          // row within an 8-row fragment group
    const int lc = 2 * (lane & 3);     // column pair within an 8-column group

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    const int xrow   = tid & 63;
    const int xchunk = tid >> 6;
    const int wcol   = tid & 63;
    const int wchunk = tid >> 6;
    const bool wok   = (col0 + wcol) < n;
    const int  xr    = xrow < m ? xrow : m - 1;

    const unsigned int* pwp = packed_w + (size_t)col0 / BN * nw * BN + 2 * wchunk * BN + wcol;
    const __half*       psp = packed_s + (size_t)col0 / BN * ng * BN + wcol;

    uint4 rxa0 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + 32 * xchunk);
    uint4 rxa1 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + 32 * xchunk + 8);
    unsigned int rw0 = pwp[0];
    unsigned int rw1 = pwp[BN];
    float rsc = wok ? __half2float(psp[0]) : 0.0f;

    const int nstage = k / BK;
    for (int st = 0; st < nstage; ++st) {
        __syncthreads();

        *reinterpret_cast<uint4*>(&sA[xrow][16 * xchunk])     = rxa0;
        *reinterpret_cast<uint4*>(&sA[xrow][16 * xchunk + 8]) = rxa1;
        {
            unsigned int o[8];
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                const unsigned int w = wj ? rw1 : rw0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int va = (int)((w >> (8 * j)) & 15u) - 8;
                    const int vb = (int)((w >> (8 * j + 4)) & 15u) - 8;
                    __half2 h = __floats2half2_rn((float)va * rsc, (float)vb * rsc);
                    o[4 * wj + j] = *reinterpret_cast<unsigned int*>(&h);
                }
            }
            *reinterpret_cast<uint4*>(&sB[wcol][16 * wchunk])     = make_uint4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<uint4*>(&sB[wcol][16 * wchunk + 8]) = make_uint4(o[4], o[5], o[6], o[7]);
        }

        __syncthreads();

        if (st + 1 < nstage) {
            pwp += 4 * BN;
            rw0 = pwp[0];
            rw1 = pwp[BN];
            rxa0 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + (st + 1) * BK + 32 * xchunk);
            rxa1 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + (st + 1) * BK + 32 * xchunk + 8);
            if (((st + 1) & 3) == 0) psp += BN;
            rsc = wok ? __half2float(psp[0]) : 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const int kc = lc + ks;
            unsigned int b0[4], b1[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int bnr = cbase + 8 * nt + lr;
                b0[nt] = *reinterpret_cast<const unsigned int*>(&sB[bnr][kc]);
                b1[nt] = *reinterpret_cast<const unsigned int*>(&sB[bnr][kc + 8]);
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar0 = rbase + 16 * mt + lr;
                const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sA[ar0][kc]);
                const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sA[ar0 + 8][kc]);
                const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sA[ar0][kc + 8]);
                const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sA[ar0 + 8][kc + 8]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float c0 = acc[mt][nt][0], c1 = acc[mt][nt][1];
                    float c2 = acc[mt][nt][2], c3 = acc[mt][nt][3];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[nt]), "r"(b1[nt]));
                    acc[mt][nt][0] = c0; acc[mt][nt][1] = c1;
                    acc[mt][nt][2] = c2; acc[mt][nt][3] = c3;
                }
            }
        }
    }

    const int er = rbase + lr;
    const int ec = cbase + lc;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = er + 16 * mt;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = col0 + ec + 8 * nt;
            if (c < n) {
                if (r0 < m) {
                    y[(size_t)r0 * n + c]     = __float2half_rn(acc[mt][nt][0]);
                    y[(size_t)r0 * n + c + 1] = __float2half_rn(acc[mt][nt][1]);
                }
                if (r0 + 8 < m) {
                    y[(size_t)(r0 + 8) * n + c]     = __float2half_rn(acc[mt][nt][2]);
                    y[(size_t)(r0 + 8) * n + c + 1] = __float2half_rn(acc[mt][nt][3]);
                }
            }
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int nw = k / 8;
    const int total = n * nw;
    const int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    w4a16_repack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, k);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + BN - 1) / BN, 1);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
