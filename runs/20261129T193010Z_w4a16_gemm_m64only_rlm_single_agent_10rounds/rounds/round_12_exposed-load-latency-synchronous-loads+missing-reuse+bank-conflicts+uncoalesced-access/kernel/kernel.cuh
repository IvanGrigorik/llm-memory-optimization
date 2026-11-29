
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 32-column block tile (344 blocks over 142 SMs), 256 threads = 8 warps, each
// owning one 16x16 accumulator fragment (4 row bands x 2 column bands).
//
// Changes vs the previous round:
//  * the k tile is now 32 wide and BOTH the weight tile and the x tile are
//    double buffered, so the loop body is
//        [ load word(t+2) | dequant weight(t+1) | mma(t) | store x(t+1) ]
//        __syncthreads()
//    i.e. one barrier per k tile instead of two, and the weight dequantisation
//    (all ALU/shared work) now overlaps the tensor-core phase instead of
//    serialising with it.
//  * the x tile is loaded with 4 threads per row x 16 B (fully coalesced); the
//    previous 32-byte-per-thread pattern touched 4 sectors per 64 B of payload.
//  * shared memory drops to 20 KB per block so 4 blocks (32 warps) fit per SM.
//
// Exactness: the per-128-k scale is split s = s_h + s_l with s_h keeping the top
// 8 mantissa bits, so (q-8)*s_h needs <=11 bits and (q-8)*s_l <=6 - both exact
// in FP16, and the two MMA passes reproduce the plain FP32 result.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

__global__ void w4a16_repack_kernel(const unsigned int* __restrict__ qweight,
                                    const __half* __restrict__ scales,
                                    unsigned int* __restrict__ packed_w,
                                    __half* __restrict__ packed_s,
                                    int n, int nw, int ng) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nw * n; i += stride) {
        const int word = i / n;
        const int col = i - word * n;
        packed_w[i] = qweight[(size_t)col * nw + word];
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ng * n; i += stride) {
        const int g = i / n;
        const int col = i - g * n;
        packed_s[i] = scales[(size_t)col * ng + g];
    }
}

#define CBLK 32
#define KT   32
#define LDX  40
#define NTHR 256
#define NT    2

__global__ void w4a16_gemm_kernel(const __half*, const unsigned int*, const __half*, __half*, int, int, int);

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int nw = k / 8, ng = k / W4_GROUP;
    const long long tot = (long long)nw * n;
    const int threads = 256;
    int blocks = (int)((tot + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    w4a16_repack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, nw, ng);
    // make sure the 100 KB shared-memory carveout is available (4 blocks / SM)
    cudaFuncSetAttribute((const void*)w4a16_gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

__device__ __forceinline__ __half2 h2_from_u32(unsigned int u) {
    return __halves2half2(__ushort_as_half((unsigned short)(u & 0xFFFFu)),
                          __ushort_as_half((unsigned short)(u >> 16)));
}

// One packed word -> 8 halves equal to (nibble - 8), exact.
__device__ __forceinline__ void dequant_one(unsigned int A, __half2* out) {
    const unsigned int C64 = 0x64646464u;
    const unsigned int Xa = A & 0x0F0F0F0Fu;         // a0 a2 a4 a6
    const unsigned int Xb = (A >> 4) & 0x0F0F0F0Fu;  // a1 a3 a5 a7
    const unsigned int P = __byte_perm(Xa, C64, 0x4240);   // 1024+a0 , 1024+a4
    const unsigned int Q = __byte_perm(Xb, C64, 0x4240);   // 1024+a1 , 1024+a5
    const unsigned int R = __byte_perm(Xa, C64, 0x4341);   // 1024+a2 , 1024+a6
    const unsigned int S = __byte_perm(Xb, C64, 0x4341);   // 1024+a3 , 1024+a7
    const __half2 M = __floats2half2_rn(1032.f, 1032.f);
    out[0] = __hsub2(h2_from_u32(__byte_perm(P, Q, 0x5410)), M);   // a0 a1
    out[1] = __hsub2(h2_from_u32(__byte_perm(R, S, 0x5410)), M);   // a2 a3
    out[2] = __hsub2(h2_from_u32(__byte_perm(P, Q, 0x7632)), M);   // a4 a5
    out[3] = __hsub2(h2_from_u32(__byte_perm(R, S, 0x7632)), M);   // a6 a7
}

using namespace nvcuda;

__global__ __launch_bounds__(NTHR, 4) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ pw,
                                                             const __half* __restrict__ ps,
                                                             __half* __restrict__ y, int m, int n, int k) {
    __shared__ __align__(16) __half sx[NT * 64 * LDX];     // x tiles      [row][kk]
    __shared__ __align__(16) __half swh[NT * CBLK * LDX];  // weights hi   [col][kk]
    __shared__ __align__(16) __half swl[NT * CBLK * LDX];  // weights lo   [col][kk]

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (warp & 3) * 16;
    const int col0 = (warp >> 2) * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // ---- staging roles (clamped, so the loop stays branch free)
    const int dcl   = tid & 31;                    // dequant column (threads 0..127)
    const int dwr   = (tid >> 5) & 3;              // word row 0..3
    const int dcol  = (c0 + dcl < n) ? (c0 + dcl) : (n - 1);
    const int xr    = tid >> 2;                    // x row 0..63
    const int xq    = (tid & 3) * 8;               // x half offset 0/8/16/24
    const int xrc   = (xr < m) ? xr : (m - 1);

    const __half* xp = x + (size_t)xrc * k + xq;            // += KT halves
    const unsigned int* wp = pw + (size_t)dwr * n + dcol;   // += 4*n per tile
    const __half* spp = ps + dcol;                          // += n per group
    const int ntile = k / KT;

    __half* const ph = &swh[dcl * LDX + dwr * 8];           // += CBLK*LDX per stage
    __half* const pl = &swl[dcl * LDX + dwr * 8];
    __half* const px = &sx[xr * LDX + xq];                  // += 64*LDX per stage

    __half2 s_h = __floats2half2_rn(0.f, 0.f), s_l = s_h;

    // ---- prologue: stage tile 0 and prefetch word(1) / x(1)
    const __half s0 = *spp;
    {
        const __half2 s2 = __halves2half2(s0, s0);
        const unsigned int sb = *reinterpret_cast<const unsigned int*>(&s2);
        const unsigned int shb = sb & 0xFFF8FFF8u;
        s_h = *reinterpret_cast<const __half2*>(&shb);
        s_l = __hsub2(s2, s_h);
    }
    {
        __half2 o[4];
        dequant_one(wp[0], o);
        __half2 hh[4], ll[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hh[j] = __hmul2(o[j], s_h);
            ll[j] = __hmul2(o[j], s_l);
        }
        *((float4*)ph) = *((float4*)hh);
        *((float4*)pl) = *((float4*)ll);
        *((float4*)px) = *((const float4*)xp);
    }
    unsigned int wnext = wp[4 * n];                        // word(1)
    float4 xnext = *((const float4*)(xp + KT));            // x(1) (clamped below)
    wp += 4 * n;
    xp += KT;
    __syncthreads();

    for (int t = 0; t < ntile; ++t) {
        const int cur = (t & 1) * (64 * LDX);
        const int cw  = (t & 1) * (CBLK * LDX);
        const int nxt = (t & 1) ? 0 : (64 * LDX);
        const int nwt = (t & 1) ? 0 : (CBLK * LDX);

        // ---- dequantise weight tile t+1 into the other stage
        if ((t & 3) == 3 && t + 1 < ntile) {               // new 128-k group
            spp += n;
            const __half2 s2 = __halves2half2(*spp, *spp);
            const unsigned int sb = *reinterpret_cast<const unsigned int*>(&s2);
            const unsigned int shb = sb & 0xFFF8FFF8u;
            s_h = *reinterpret_cast<const __half2*>(&shb);
            s_l = __hsub2(s2, s_h);
        }
        if (tid < 128) {
            __half2 o[4];
            dequant_one(wnext, o);
            __half2 hh[4], ll[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                hh[j] = __hmul2(o[j], s_h);
                ll[j] = __hmul2(o[j], s_l);
            }
            *((float4*)(ph + nwt)) = *((float4*)hh);
            *((float4*)(pl + nwt)) = *((float4*)ll);
        }

        // ---- prefetch word(t+2) and x(t+1)
        const size_t step = (t + 2 < ntile) ? (size_t)4 * n : (size_t)0;
        wnext = wp[step];
        wp += step;
        const float4 xcur = xnext;
        xnext = *((const float4*)(xp + ((t + 1 < ntile) ? KT : 0)));

        // ---- tensor core phase on stage t
#pragma unroll
        for (int q = 0; q < KT / 16; ++q) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sx[cur + row0 * LDX + q * 16], LDX);
            wmma::load_matrix_sync(fb, &swh[cw + col0 * LDX + q * 16], LDX);
            wmma::mma_sync(acc, fa, fb, acc);
            wmma::load_matrix_sync(fb, &swl[cw + col0 * LDX + q * 16], LDX);
            wmma::mma_sync(acc, fa, fb, acc);
        }

        // ---- publish x(t+1) into the other stage
        *((float4*)(px + nxt)) = xcur;
        xp += KT;
        __syncthreads();
    }

    // ---- epilogue: reuse the x staging as float scratch
    float* buf = reinterpret_cast<float*>(&sx[0]) + warp * 256;
    wmma::store_matrix_sync(buf, acc, 16, wmma::mem_row_major);
    __syncwarp();
    const int r = lane >> 1;
    const int c = (lane & 1) * 8;
    const int row = row0 + r;
    const int colb = c0 + col0 + c;
    if (row < m) {
        __half2 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = __floats2half2_rn(buf[r * 16 + c + 2 * j], buf[r * 16 + c + 2 * j + 1]);
        __half* dst = y + (size_t)row * n + colb;
        if (colb + 8 <= n) {
            *((float4*)dst) = *((float4*)o);
        } else {
            const __half* oh = (const __half*)o;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (colb + j < n) dst[j] = oh[j];
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
