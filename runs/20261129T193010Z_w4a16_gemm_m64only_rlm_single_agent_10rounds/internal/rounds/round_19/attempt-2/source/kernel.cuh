
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 80-column block tile: n=11008 gives exactly 138 blocks, one per SM.
// 640 threads = 20 warps (4 row bands x 5 column bands), one 16x16 accumulator
// fragment per warp.  k tile = a whole 128-k group.
//
// Exact with one mma per k16: weights are staged as the exact integers (q-8)
// and a group accumulator is folded into the total every 128 k with the exact
// FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
//
// This round: both the weight tile and the x tile are double buffered, so the
// loop body is
//     [dequantise + stage group g+1 | 8 x (ldmatrix A, ldmatrix B, mma) | fold g]
//     one barrier per group
// i.e. the nibble dequantisation (which is ~40% of all instructions and used to
// sit in a serialised phase between two barriers) now shares the issue slots
// with the tensor-core phase, and there is a single barrier per 128 k.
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

#define CBLK 80
#define KT   128
#define LDX  136
#define NTHR 640
#define XSF  (64 * LDX / 8)     // float4 stride between the two x stages
#define WSF  (CBLK * LDX / 8)   // float4 stride between the two weight stages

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
    // 2 double-buffered tiles: 78 KB, so it must be dynamic shared memory
    cudaFuncSetAttribute((const void*)w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)((2 * 64 * LDX + 2 * CBLK * LDX) * sizeof(__half)));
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

__global__ __launch_bounds__(NTHR, 1) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ pw,
                                                             const __half* __restrict__ ps,
                                                             __half* __restrict__ y, int m, int n, int k) {
    // dynamic shared memory: 2 x (64 x LDX) x halves for x, then the weights
    extern __shared__ __align__(16) __half smem[];
    __half* const sxb = smem;                        // [stage][row][kk]
    __half* const swb = smem + 2 * 64 * LDX;         // [stage][col][kk] = (q-8)

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (warp & 3) * 16;
    const int col0 = (warp >> 2) * 16;
    const int tl   = lane & 3;                      // accumulator column pair

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, accg;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fill_fragment(accg, 0.0f);

    // ---- staging roles (clamped, so the loop stays branch free)
    const int dcl  = tid % CBLK;                    // tile-local column
    const int dwr  = tid / CBLK;                    // 0..7 -> word rows 2dwr, 2dwr+1
    const int xr   = tid >> 3;                      // x row 0..63 (threads 0..511)
    const int xj   = (tid & 7) * 8;                 // 0/8/.../56 halves (and +64)
    const int dcol = (c0 + dcl < n) ? (c0 + dcl) : (n - 1);
    const int xrc  = (xr < m) ? xr : (m - 1);

    float4* const dx0 = (float4*)&sxb[xr * LDX + xj];       // += stage stride
    float4* const dx1 = (float4*)&sxb[xr * LDX + 64 + xj];
    float4* const dw0 = (float4*)&swb[dcl * LDX + dwr * 16];
    float4* const dw1 = (float4*)&swb[dcl * LDX + dwr * 16 + 8];
    const __half* xp = x + (size_t)xrc * k + xj;
    const unsigned int* wp0 = pw + (size_t)(2 * dwr) * n + dcol;      // word row 2dwr
    const unsigned int* wp1 = pw + (size_t)(2 * dwr + 1) * n + dcol;  // word row 2dwr+1
    const long wstep = 16L * n;                                       // 16 words per group
    const int ng = k / KT;

    // scale pairs of this lane's four accumulator columns
    const int cA = (c0 + col0 + 2 * tl < n - 1) ? (c0 + col0 + 2 * tl) : (n - 2);
    const int cB = (c0 + col0 + 8 + 2 * tl < n - 1) ? (c0 + col0 + 8 + 2 * tl) : (n - 2);
    const __half* spA = ps + (size_t)cA;
    const __half* spB = ps + (size_t)cB;

    // ---- prologue: stage group 0 into stage 0, fill the pipeline registers
    {
        __half2 o0[4], o1[4];
        dequant_one(wp0[0], o0);
        dequant_one(wp1[0], o1);
        *dw0 = *((float4*)o0);
        *dw1 = *((float4*)o1);
        if (tid < 512) {
            *dx0 = *((const float4*)(xp));
            *dx1 = *((const float4*)(xp + 64));
            xp += KT;
        }
    }
    unsigned int wc0 = wp0[wstep], wc1 = wp1[wstep];                       // words(1)
    unsigned int wn0 = (ng > 2) ? wp0[2 * wstep] : 0u;                     // words(2)
    unsigned int wn1 = (ng > 2) ? wp1[2 * wstep] : 0u;
    wp0 += 2 * wstep;
    wp1 += 2 * wstep;
    float4 nx0, nx1;
    if (tid < 512) {
        nx0 = *((const float4*)(xp));
        nx1 = *((const float4*)(xp + 64));
    }
    __syncthreads();

#define FOLD                                                           \
    {                                                                  \
        const float2 sA = __half22float2(*((const __half2*)(spA)));     \
        const float2 sB = __half22float2(*((const __half2*)(spB)));     \
        acc.x[0] += sA.x * accg.x[0];                                   \
        acc.x[1] += sA.y * accg.x[1];                                   \
        acc.x[2] += sA.x * accg.x[2];                                   \
        acc.x[3] += sA.y * accg.x[3];                                   \
        acc.x[4] += sB.x * accg.x[4];                                   \
        acc.x[5] += sB.y * accg.x[5];                                   \
        acc.x[6] += sB.x * accg.x[6];                                   \
        acc.x[7] += sB.y * accg.x[7];                                   \
        accg.x[0] = 0.f; accg.x[1] = 0.f; accg.x[2] = 0.f; accg.x[3] = 0.f; \
        accg.x[4] = 0.f; accg.x[5] = 0.f; accg.x[6] = 0.f; accg.x[7] = 0.f; \
        spA += n; spB += n;                                             \
    }

    // one group: stage group g+1 into the WRITE buffers while group g's tiles
    // are consumed by the tensor cores, then a single barrier
#define BODY(READ, WRITE, WST, XST)                                     \
    {                                                                   \
        __half2 o0[4], o1[4];                                           \
        dequant_one(wc0, o0);                                           \
        dequant_one(wc1, o1);                                           \
        *(dw0 + (WRITE) * WSF) = *((float4*)o0);                        \
        *(dw1 + (WRITE) * WSF) = *((float4*)o1);                        \
        if (tid < 512) {                                                \
            *(dx0 + (WRITE) * XSF) = nx0;                               \
            *(dx1 + (WRITE) * XSF) = nx1;                               \
            nx0 = *((const float4*)(xp + (XST)));                       \
            nx1 = *((const float4*)(xp + (XST) + 64));                  \
            xp += (XST);                                                \
        }                                                               \
        wc0 = wn0; wc1 = wn1;                                           \
        wn0 = wp0[(WST)]; wn1 = wp1[(WST)];                             \
        wp0 += (WST); wp1 += (WST);                                     \
        _Pragma("unroll")                                               \
        for (int q = 0; q < KT / 16; ++q) {                             \
            wmma::load_matrix_sync(fa, &sxb[(READ) * 64 * LDX + row0 * LDX + q * 16], LDX); \
            wmma::load_matrix_sync(fb, &swb[(READ) * CBLK * LDX + col0 * LDX + q * 16], LDX); \
            wmma::mma_sync(accg, fa, fb, accg);                         \
        }                                                               \
        __syncthreads();                                                \
        FOLD                                                            \
    }

    for (int g = 0; g + 1 < ng; g += 2) {
        const long wA = (g + 3 < ng) ? wstep : 0L;
        const long wB = (g + 4 < ng) ? wstep : 0L;
        const int  xA = (g + 2 < ng) ? KT : 0;
        const int  xB = (g + 3 < ng) ? KT : 0;
        BODY(0, 1, wA, xA)          // group g     from stage 0, stage g+1 into 1
        BODY(1, 0, wB, xB)          // group g+1   from stage 1, stage g+2 into 0
    }
    if (ng & 1) {                   // odd number of groups: last one is in stage 0
        _Pragma("unroll")
        for (int q = 0; q < KT / 16; ++q) {
            wmma::load_matrix_sync(fa, &sxb[row0 * LDX + q * 16], LDX);
            wmma::load_matrix_sync(fb, &swb[col0 * LDX + q * 16], LDX);
            wmma::mma_sync(accg, fa, fb, accg);
        }
        __syncthreads();
        FOLD
    }
#undef BODY
#undef FOLD

    // ---- epilogue: reuse the x staging as float scratch
    float* buf = reinterpret_cast<float*>(sxb) + warp * 256;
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
    const size_t smem = (size_t)(2 * 64 * LDX + 2 * CBLK * LDX) * sizeof(__half);
    w4a16_gemm_kernel<<<grid, NTHR, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
