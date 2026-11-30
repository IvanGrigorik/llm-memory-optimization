
// W4A16 GEMM, v15: same tensor-core main loop as round 9 (exact integer weights, per-128
// scale folded into the FP32 accumulator, 64x64 block tile, 4 warps of 32x32, BK=32,
// split-K=4), but the epilogue is fused into the kernel: the last split-K block of each
// tile (detected with a per-tile counter) converts the summed FP32 tile to FP16, writes y
// and re-zeroes the scratch, so there is no separate memset and no separate cast kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

constexpr int BN     = 64;
constexpr int BK     = 32;
constexpr int NTHR   = 128;
constexpr int SPLITK = 4;
constexpr int SROW   = 40;
constexpr int BPSM   = 5;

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
                  float* __restrict__ accbuf,
                  __half* __restrict__ y,
                  int* __restrict__ counters,
                  int m, int n, int k) {
    __shared__ __align__(16) __half sA[64][SROW];
    __shared__ __align__(16) __half sB[64][SROW];
    __shared__ __half sS[64];
    __shared__ int sLast;

    const int tile = blockIdx.x;
    const int sp   = blockIdx.y;
    const int col0 = tile * BN;
    const int nw   = k >> 3;
    const int ng   = k / W4_GROUP;
    const int kper = k / SPLITK;
    const int kb0  = sp * kper;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rbase = (warp >> 1) * 32;
    const int cbase = (warp & 1) * 32;
    const int lr = lane >> 2;
    const int lc = 2 * (lane & 3);

    float C[2][4][4];
    float T[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 4; ++q) { C[mt][nt][q] = 0.0f; T[mt][nt][q] = 0.0f; }

    const int xrow   = tid & 63;
    const int xchunk = tid >> 6;
    const int wcol   = tid & 63;
    const int wchunk = tid >> 6;
    const int  xr    = xrow < m ? xrow : m - 1;
    const int  wsrc  = (col0 + wcol < n) ? wcol : (n - 1 - col0);

    const unsigned int* pwp = packed_w + (size_t)tile * nw * BN + (size_t)(kb0 >> 3) * BN
                              + 2 * wchunk * BN + wsrc;
    const __half* psp = packed_s + (size_t)tile * ng * BN + (kb0 / W4_GROUP) * BN + wsrc;

    uint4    rxa0 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + 16 * xchunk);
    uint4    rxa1 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + 16 * xchunk + 8);
    unsigned int rw0 = pwp[0];
    unsigned int rw1 = pwp[BN];
    float rsc = (tid < 64) ? __half2float(psp[0]) : 0.0f;

    const int nstage = kper / BK;
    const int ngroup = kper / W4_GROUP;
    for (int g = 0; g < ngroup; ++g) {
        for (int sub = 0; sub < W4_GROUP / BK; ++sub) {
            const int st = g * (W4_GROUP / BK) + sub;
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
                        __half2 h = __floats2half2_rn((float)va, (float)vb);
                        o[4 * wj + j] = *reinterpret_cast<unsigned int*>(&h);
                    }
                }
                *reinterpret_cast<uint4*>(&sB[wcol][16 * wchunk])     = make_uint4(o[0], o[1], o[2], o[3]);
                *reinterpret_cast<uint4*>(&sB[wcol][16 * wchunk + 8]) = make_uint4(o[4], o[5], o[6], o[7]);
            }
            if (sub == 0 && tid < 64) sS[tid] = __float2half_rn(rsc);

            __syncthreads();

            if (st + 1 < nstage) {
                pwp += 4 * BN;
                rw0 = pwp[0];
                rw1 = pwp[BN];
                rxa0 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + (st + 1) * BK + 16 * xchunk);
                rxa1 = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + (st + 1) * BK + 16 * xchunk + 8);
                if (sub == W4_GROUP / BK - 1) {
                    psp += BN;
                    rsc = (tid < 64) ? __half2float(psp[0]) : 0.0f;
                }
            }

            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                const int kc = lc + ks;
                unsigned int bf[4][2];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = cbase + 8 * nt + lr;
                    bf[nt][0] = *reinterpret_cast<const unsigned int*>(&sB[br][kc]);
                    bf[nt][1] = *reinterpret_cast<const unsigned int*>(&sB[br][kc + 8]);
                }
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int ar = rbase + 16 * mt + lr;
                    const unsigned int a0 = *reinterpret_cast<const unsigned int*>(&sA[ar][kc]);
                    const unsigned int a1 = *reinterpret_cast<const unsigned int*>(&sA[ar + 8][kc]);
                    const unsigned int a2 = *reinterpret_cast<const unsigned int*>(&sA[ar][kc + 8]);
                    const unsigned int a3 = *reinterpret_cast<const unsigned int*>(&sA[ar + 8][kc + 8]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(C[mt][nt][0]), "+f"(C[mt][nt][1]),
                                       "+f"(C[mt][nt][2]), "+f"(C[mt][nt][3])
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bf[nt][0]), "r"(bf[nt][1]));
                    }
                }
            }
        }

        float sf[4][2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 2; ++q)
                sf[nt][q] = __half2float(sS[cbase + 8 * nt + lc + q]);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    T[mt][nt][q] = fmaf(sf[nt][q & 1], C[mt][nt][q], T[mt][nt][q]);
                    C[mt][nt][q] = 0.0f;
                }
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = col0 + cbase + 8 * nt + lc;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = rbase + 16 * mt + lr + (q >> 1) * 8;
                const int cc  = c + (q & 1);
                if (cc < n && row < m) atomicAdd(accbuf + (size_t)row * n + cc, T[mt][nt][q]);
            }
        }
    }

    // ---- fused epilogue: the last split-K block of this tile converts and re-zeroes
    __threadfence();
    __syncthreads();
    if (tid == 0) sLast = (atomicAdd(&counters[tile], 1) == SPLITK - 1) ? 1 : 0;
    __syncthreads();
    if (!sLast) return;
    __threadfence();

    for (int i = tid; i < BN * 64; i += NTHR) {
        const int r  = i >> 6;
        const int cc = col0 + (i & 63);
        if (r < m && cc < n) {
            const float v = accbuf[(size_t)r * n + cc];
            accbuf[(size_t)r * n + cc] = 0.0f;
            y[(size_t)r * n + cc] = __float2half_rn(v);
        }
    }
    if (tid == 0) counters[tile] = 0;
}

static float* g_acc = nullptr;
static size_t g_acc_cap = 0;
static int*   g_cnt = nullptr;
static int    g_cnt_cap = 0;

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
    const size_t need = (size_t)m * n * sizeof(float);
    if (need > g_acc_cap) {
        if (g_acc) cudaFree(g_acc);
        cudaMalloc(&g_acc, need);
        cudaMemsetAsync(g_acc, 0, need, stream);
        g_acc_cap = need;
    }
    const int ntile = (n + BN - 1) / BN;
    if (ntile > g_cnt_cap) {
        if (g_cnt) cudaFree(g_cnt);
        cudaMalloc(&g_cnt, (size_t)ntile * sizeof(int));
        cudaMemsetAsync(g_cnt, 0, (size_t)ntile * sizeof(int), stream);
        g_cnt_cap = ntile;
    }
    const dim3 grid(ntile, SPLITK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, g_acc, y, g_cnt, m, n, k);
}
