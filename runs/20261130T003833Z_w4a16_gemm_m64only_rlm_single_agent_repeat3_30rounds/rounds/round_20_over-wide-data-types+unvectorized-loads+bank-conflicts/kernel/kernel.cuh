
// W4A16 GEMM, v14: tensor cores with EXACT weights (nibble-8 is exact in FP16) and the
// per-128 FP16 scale folded into the FP32 accumulator once per k group (T += scale*C).
// Change vs round 7: warp tile 32x32 (2 m16 x 4 n8) instead of 16x32, which halves the
// replication of the weight (B) fragments in shared memory, and 4 warps per block
// (128 threads) so 5 blocks/SM fit. Block tile stays 64x64; BK=32 stages, 40-half padded
// shared rows, pipelined global prefetch, split-K=4 with fp32 atomics + FP16 cast.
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

__device__ __forceinline__ void red_add(float* p, float v) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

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
                  int m, int n, int k) {
    __shared__ __align__(16) __half sA[64][SROW];
    __shared__ __align__(16) __half sB[64][SROW];
    __shared__ __half sS[64];

    const int tile = blockIdx.x;
    const int sp   = blockIdx.y;
    const int col0 = tile * BN;
    const int nw   = k >> 3;
    const int ng   = k / W4_GROUP;
    const int kper = k / SPLITK;
    const int kb0  = sp * kper;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int rbase = (warp >> 1) * 32;   // 32 rows
    const int cbase = (warp & 1) * 32;    // 32 cols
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
    const int xchunk = tid >> 6;          // 0..1, 16 halves each
    const int wcol   = tid & 63;
    const int wchunk = tid >> 6;          // 0..1, 2 packed words each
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

            {   // same 8-wide k permutation as sB: (0,4),(1,5),(2,6),(3,7)
                uint4 t0, t1;
                t0.x = __byte_perm(rxa0.x, rxa0.z, 0x5410u);
                t0.y = __byte_perm(rxa0.x, rxa0.z, 0x7632u);
                t0.z = __byte_perm(rxa0.y, rxa0.w, 0x5410u);
                t0.w = __byte_perm(rxa0.y, rxa0.w, 0x7632u);
                t1.x = __byte_perm(rxa1.x, rxa1.z, 0x5410u);
                t1.y = __byte_perm(rxa1.x, rxa1.z, 0x7632u);
                t1.z = __byte_perm(rxa1.y, rxa1.w, 0x5410u);
                t1.w = __byte_perm(rxa1.y, rxa1.w, 0x7632u);
                *reinterpret_cast<uint4*>(&sA[xrow][16 * xchunk])     = t0;
                *reinterpret_cast<uint4*>(&sA[xrow][16 * xchunk + 8]) = t1;
            }
            {
                // Nibbles are expanded 2-at-a-time: a mask leaves nibble pairs (0,4), (1,5),
                // (2,6), (3,7) in the low byte of each half; __byte_perm interleaves them with
                // 0x64 so each half is exactly 1024+nibble, then one __hsub2 gives the exact
                // integer weight. k is therefore stored in the order (0,4,1,5,2,6,3,7) inside
                // every 8-wide block, and sA is permuted identically, so the MMA sum is
                // unchanged (a consistent k permutation only reorders the accumulation).
                const unsigned int C64 = 0x64646464u;
                const __half2 c1032 = __half2half2(__ushort_as_half(0x6408));
                unsigned int o[8];
                #pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    const unsigned int w = wj ? rw1 : rw0;
                    const unsigned int z0 = w & 0x000F000Fu;
                    const unsigned int z1 = (w >> 4) & 0x000F000Fu;
                    const unsigned int z2 = (w >> 8) & 0x000F000Fu;
                    const unsigned int z3 = (w >> 12) & 0x000F000Fu;
                    unsigned int p0 = __byte_perm(z0, C64, 0x6240u);
                    unsigned int p1 = __byte_perm(z1, C64, 0x6240u);
                    unsigned int p2 = __byte_perm(z2, C64, 0x6240u);
                    unsigned int p3 = __byte_perm(z3, C64, 0x6240u);
                    __half2 q0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), c1032);
                    __half2 q1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), c1032);
                    __half2 q2 = __hsub2(*reinterpret_cast<const __half2*>(&p2), c1032);
                    __half2 q3 = __hsub2(*reinterpret_cast<const __half2*>(&p3), c1032);
                    o[4 * wj + 0] = *reinterpret_cast<const unsigned int*>(&q0);
                    o[4 * wj + 1] = *reinterpret_cast<const unsigned int*>(&q1);
                    o[4 * wj + 2] = *reinterpret_cast<const unsigned int*>(&q2);
                    o[4 * wj + 3] = *reinterpret_cast<const unsigned int*>(&q3);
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
                if (cc < n && row < m) red_add(accbuf + (size_t)row * n + cc, T[mt][nt][q]);
            }
        }
    }
}

__global__ void w4a16_cast_kernel(const float* __restrict__ a, __half* __restrict__ y, int total) {
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base + 4 <= total) {
        const float4 v = *reinterpret_cast<const float4*>(a + base);
        *reinterpret_cast<__half2*>(y + base)     = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(y + base + 2) = __floats2half2_rn(v.z, v.w);
    } else {
        for (int i = base; i < total; ++i) y[i] = __float2half_rn(a[i]);
    }
}

static float* g_acc = nullptr;
static size_t g_acc_cap = 0;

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
        g_acc_cap = need;
    }
    cudaMemsetAsync(g_acc, 0, need, stream);
    const dim3 grid((n + BN - 1) / BN, SPLITK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, g_acc, m, n, k);
    const int total = m * n;
    const int threads = 256;
    const int blocks = (total + threads * 4 - 1) / (threads * 4);
    w4a16_cast_kernel<<<blocks, threads, 0, stream>>>(g_acc, y, total);
}
