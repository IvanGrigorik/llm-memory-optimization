
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 64x32 block tile (344 blocks over 142 SMs), 256 threads = 8 warps, each
// owning one 16x16 accumulator fragment (4 row bands x 2 column bands).
//
// KEY CHANGE: the per-128-k group scale is no longer applied to the weights
// (which needed two FP16 halves = two MMA passes to stay exact).  The weights
// are staged as the exact small integers (q-8), one MMA pass per k16 step, into
// a *per-group* accumulator; every 128 k the group accumulator is folded into
// the total with the exact FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
// That halves the tensor-core work, the ldmatrix traffic and the weight staging
// while being *more* accurate (products are exact in FP32, one rounding per
// fold).  The scale factors of all 32 groups x 32 columns are preloaded into
// shared memory as floats once per block.
//
// The last k tile is peeled so the packed-word prefetch never needs a bounds
// select (the previous version paid ~8 address instructions per tile for it).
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
#define KT   64
#define LDX  72
#define NTHR 256
#define NGMAX 32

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
    __shared__ __align__(16) __half sx[64][LDX];      // x tile      [row][kk]
    __shared__ __align__(16) __half sw[CBLK][LDX];    // weights     [col][kk] = (q-8)
    __shared__ __align__(16) float ssc[NGMAX][CBLK];  // group scales (fp32)

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (warp & 3) * 16;
    const int col0 = (warp >> 2) * 16;
    const int tl   = lane & 3;
    const int ng   = k / W4_GROUP;
    const int ngl  = (ng < NGMAX) ? ng : NGMAX;

    // ---- preload this block's group scales as fp32
    {
        const int col  = tid & 31;
        const int gq   = tid >> 5;                 // 0..7 -> groups 4gq..4gq+3
        const int dcolS = (c0 + col < n) ? (c0 + col) : (n - 1);
        const __half* sp = ps + (size_t)dcolS * ng + 4 * gq;
        if (4 * gq < ng) {
            const __half2 h0 = *((const __half2*)sp);
            const __half2 h1 = *((const __half2*)(sp + 2));
            ssc[4 * gq + 0][col] = __low2float(h0);
            ssc[4 * gq + 1][col] = __high2float(h0);
            ssc[4 * gq + 2][col] = __low2float(h1);
            ssc[4 * gq + 3][col] = __high2float(h1);
        }
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, accg;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fill_fragment(accg, 0.0f);

    // staging roles (clamped, so the loop stays branch free)
    const int sl   = tid & 31;                     // tile-local column
    const int dwr  = tid >> 5;                     // word row 0..7
    const int xr   = tid >> 2;                     // x row 0..63
    const int xq   = (tid & 3) * 8;                // 0/8/16/24 halves
    const int dcol = (c0 + sl < n) ? (c0 + sl) : (n - 1);
    const int xrc  = (xr < m) ? xr : (m - 1);

    float4* const dst_x0 = (float4*)&sx[xr][xq];
    float4* const dst_x1 = (float4*)&sx[xr][xq + 8];
    float4* const dst_w  = (float4*)&sw[sl][dwr * 8];
    const __half* xp = x + (size_t)xrc * k + xq;
    const unsigned int* wp = pw + (size_t)dwr * n + dcol;
    const long wstep = 8L * n;

    unsigned int wpref = wp[0];

    auto fold = [&](int g) {
        const float2 sAB = *((const float2*)(&ssc[g][col0 + 2 * tl]));
        const float2 sCD = *((const float2*)(&ssc[g][col0 + 8 + 2 * tl]));
        acc.x[0] = fmaf(sAB.x, accg.x[0], acc.x[0]);
        acc.x[1] = fmaf(sAB.y, accg.x[1], acc.x[1]);
        acc.x[2] = fmaf(sAB.x, accg.x[2], acc.x[2]);
        acc.x[3] = fmaf(sAB.y, accg.x[3], acc.x[3]);
        acc.x[4] = fmaf(sCD.x, accg.x[4], acc.x[4]);
        acc.x[5] = fmaf(sCD.y, accg.x[5], acc.x[5]);
        acc.x[6] = fmaf(sCD.x, accg.x[6], acc.x[6]);
        acc.x[7] = fmaf(sCD.y, accg.x[7], acc.x[7]);
        wmma::fill_fragment(accg, 0.0f);
    };

#define STAGE(LOADW)                                                   \
    {                                                                  \
        const unsigned int wcur = wpref;                               \
        LOADW;                                                         \
        wp += wstep;                                                   \
        *dst_x0 = *((const float4*)(xp));                              \
        *dst_x1 = *((const float4*)(xp + 8));                          \
        xp += KT;                                                      \
        __half2 o[4];                                                  \
        dequant_one(wcur, o);                                          \
        *dst_w = *((float4*)o);                                        \
    }
#define MMA_TILE                                                       \
    _Pragma("unroll")                                                  \
    for (int q = 0; q < KT / 16; ++q) {                                \
        wmma::load_matrix_sync(fa, &sx[row0][q * 16], LDX);            \
        wmma::load_matrix_sync(fb, &sw[col0][q * 16], LDX);            \
        wmma::mma_sync(accg, fa, fb, accg);                            \
    }

    for (int g = 0; g + 1 < ngl; ++g) {
        STAGE(wpref = wp[wstep])
        __syncthreads();
        MMA_TILE
        __syncthreads();
        STAGE(wpref = wp[wstep])
        __syncthreads();
        MMA_TILE
        __syncthreads();
        fold(g);
    }
    // ---- last group: the first tile still loads the last packed word, only the
    // final tile skips the load, so no bounds select is ever needed
    STAGE(wpref = wp[wstep])
    __syncthreads();
    MMA_TILE
    __syncthreads();
    STAGE()
    __syncthreads();
    MMA_TILE
    __syncthreads();
    fold(ngl - 1);
#undef STAGE
#undef MMA_TILE

    // ---- epilogue: reuse the x staging as float scratch
    float* buf = reinterpret_cast<float*>(&sx[0][0]) + warp * 256;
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
