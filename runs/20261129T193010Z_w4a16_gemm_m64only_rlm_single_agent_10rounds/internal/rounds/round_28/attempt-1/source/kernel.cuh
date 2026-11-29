
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 96-column block tile: n=11008 gives 115 blocks, all resident in one wave on
// the 142-SM part.  384 threads = 12 warps; k tile = a whole 128-k group.
//
// Exact with one mma per k16: weights are staged as the exact integers (q-8)
// and a group accumulator is folded into the total every 128 k with the exact
// FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
//
// The kernel is bound by the shared-memory pipe, and ldmatrix costs
// 256/cols + 256/rows bytes per output of a warp's tile.  Each warp now owns a
// 32x32 tile (four 16x16 accumulators = 4 ldmatrix for 8 mma, i.e. the minimum
// 0.5 ldmatrix per mma) instead of 16x16 (1.0 per mma), halving ldmatrix
// traffic per output to 16 B.  To keep 12 warps at that shape each group's
// k range is split two ways (warps 0-5 take k16 steps 0-3, warps 6-11 steps
// 4-7); the halves are summed once in the epilogue.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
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

#define CBLK 96
#define KT   128
#define LDX  136
#define NTHR 384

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

// bit-cast of a 32-bit value that already holds two halves (no instructions)
__device__ __forceinline__ __half2 u32_as_h2(unsigned int u) {
    return *reinterpret_cast<const __half2*>(&u);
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
    out[0] = __hsub2(u32_as_h2(__byte_perm(P, Q, 0x5410)), M);   // a0 a1
    out[1] = __hsub2(u32_as_h2(__byte_perm(R, S, 0x5410)), M);   // a2 a3
    out[2] = __hsub2(u32_as_h2(__byte_perm(P, Q, 0x7632)), M);   // a4 a5
    out[3] = __hsub2(u32_as_h2(__byte_perm(R, S, 0x7632)), M);   // a6 a7
}

__device__ __forceinline__ unsigned int sm_addr(const void* p) {
    return (unsigned int)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldm_x4(unsigned int (&r)[4], unsigned int a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned int (&a)[4], unsigned int b0,
                                         unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ __launch_bounds__(NTHR, 1) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ pw,
                                                             const __half* __restrict__ ps,
                                                             __half* __restrict__ y, int m, int n, int k) {
    __shared__ __align__(16) __half sx[64][LDX];    // x tile      [row][kk]
    __shared__ __align__(16) __half sw[CBLK][LDX];  // weights     [col][kk] = (q-8)

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int split = warp / 6;                     // which half of the group's k16 steps
    const int tile  = warp - split * 6;             // 2 row bands x 3 column bands
    const int row0  = (tile / 3) * 32;
    const int col0  = (tile % 3) * 32;
    const int tl    = lane & 3;

    // four 16x16 fragments: [row half][column half], each two 16x8 mma fragments
    float acc[2][2][2][4], grp[2][2][2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) { acc[a][b][h][i] = 0.f; grp[a][b][h][i] = 0.f; }

    // ---- staging roles
    const int wcol = tid % CBLK;                    // 0..95
    const int wg   = (tid / CBLK) * 4;              // word rows wg..wg+3
    const int xr   = tid >> 4;                      // 0..23 (+24 per pass)
    const int xj   = (tid & 15) * 8;                // 0/8/.../120 halves

    const int dcol = (c0 + wcol < n) ? (c0 + wcol) : (n - 1);
    float4* const dw = (float4*)&sw[wcol][wg * 8];
    const unsigned int* wp = pw + (size_t)wg * n + dcol;      // += 16*n per group

    const int xr0c = (xr < m) ? xr : (m - 1);
    const int xr1c = (xr + 24 < m) ? (xr + 24) : (m - 1);
    const int xr2c = (xr + 48 < m) ? (xr + 48) : (m - 1);
    float4* const dx0 = (float4*)&sx[xr][xj];
    float4* const dx1 = (float4*)&sx[xr + 24][xj];
    float4* const dx2 = (float4*)&sx[xr + 48][xj];
    const __half* xp0 = x + (size_t)xr0c * k + xj;
    const __half* xp1 = x + (size_t)xr1c * k + xj;
    const __half* xp2 = x + (size_t)xr2c * k + xj;
    const long wstep = 16L * n;
    const int ng = k / KT;

    // ldmatrix bases: lane offset once, then per-k constants
    const unsigned int lane_off = (unsigned int)(((lane & 15) * LDX + 8 * (lane >> 4)) * 2);
    const unsigned int koff = (unsigned int)(split * 128);          // 64 halves
    const unsigned int sa0 = sm_addr(&sx[0][0]) + lane_off + (unsigned int)(row0 * LDX * 2) + koff;
    const unsigned int sa1 = sa0 + 16 * LDX * 2;
    const unsigned int sb0 = sm_addr(&sw[0][0]) + lane_off + (unsigned int)(col0 * LDX * 2) + koff;
    const unsigned int sb1 = sb0 + 16 * LDX * 2;

    // scale pairs: fragment columns are col0 + 16*ch + 8*h + 2*tl, +1
    const int cs[4] = {c0 + col0 + 2 * tl, c0 + col0 + 8 + 2 * tl, c0 + col0 + 16 + 2 * tl,
                       c0 + col0 + 24 + 2 * tl};
    float2 sc[4];
    __half2 s0 = __halves2half2(ps[(cs[0] < n - 1) ? cs[0] : (n - 2)], 0.f);
    (void)s0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int cc = (cs[i] < n - 1) ? cs[i] : (n - 2);
        sc[i] = __half22float2(*((const __half2*)(ps + (size_t)cc)));
    }

    unsigned int wpf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wpf[i] = wp[i * n];
    float4 nx0 = *((const float4*)(xp0));
    float4 nx1 = *((const float4*)(xp1));
    float4 nx2 = *((const float4*)(xp2));

#define STAGE_X                                                        \
    *dx0 = nx0;                                                        \
    *dx1 = nx1;                                                        \
    *dx2 = nx2;
#define LOAD_X(OFF)                                                    \
    nx0 = *((const float4*)(xp0 + (OFF)));                             \
    nx1 = *((const float4*)(xp1 + (OFF)));                             \
    nx2 = *((const float4*)(xp2 + (OFF)));                             \
    xp0 += (OFF); xp1 += (OFF); xp2 += (OFF);
#define STAGE_W                                                        \
    {                                                                  \
        __half2 o[4];                                                  \
        _Pragma("unroll")                                              \
        for (int i = 0; i < 4; ++i) {                                  \
            dequant_one(wpf[i], o);                                    \
            *(dw + i * 2) = *((float4*)o);                             \
        }                                                              \
    }
#define FOLD                                                           \
    {                                                                  \
#pragma unroll                                                          \
        for (int b = 0; b < 2; ++b)                                    \
#pragma unroll                                                          \
            for (int h = 0; h < 2; ++h) {                              \
                const float2 s = sc[2 * b + h];                        \
                grp[0][b][h][0] *= s.x; grp[0][b][h][1] *= s.y;         \
                grp[0][b][h][2] *= s.x; grp[0][b][h][3] *= s.y;         \
                grp[1][b][h][0] *= s.x; grp[1][b][h][1] *= s.y;         \
                grp[1][b][h][2] *= s.x; grp[1][b][h][3] *= s.y;         \
                acc[0][b][h][0] += grp[0][b][h][0];                     \
                acc[0][b][h][1] += grp[0][b][h][1];                     \
                acc[0][b][h][2] += grp[0][b][h][2];                     \
                acc[0][b][h][3] += grp[0][b][h][3];                     \
                acc[1][b][h][0] += grp[1][b][h][0];                     \
                acc[1][b][h][1] += grp[1][b][h][1];                     \
                acc[1][b][h][2] += grp[1][b][h][2];                     \
                acc[1][b][h][3] += grp[1][b][h][3];                     \
                grp[0][b][h][0] = 0.f; grp[0][b][h][1] = 0.f;           \
                grp[0][b][h][2] = 0.f; grp[0][b][h][3] = 0.f;           \
                grp[1][b][h][0] = 0.f; grp[1][b][h][1] = 0.f;           \
                grp[1][b][h][2] = 0.f; grp[1][b][h][3] = 0.f;           \
            }                                                          \
        __half2 ns;                                                    \
        _Pragma("unroll")                                              \
        for (int i = 0; i < 4; ++i) {                                  \
            const int cc = (cs[i] + n < n - 1 + n) ? (cs[i] + n) : (cs[i]); \
            sc[i] = __half22float2(*((const __half2*)(ps + (size_t)cc))); \
        }                                                              \
        (void)ns;                                                      \
    }
#define MMA_TILE                                                       \
    _Pragma("unroll")                                                  \
    for (int q = 0; q < 4; ++q) {                                      \
        unsigned int a0[4], a1[4], b0[4], b1[4];                       \
        ldm_x4(a0, sa0 + q * 32);                                      \
        ldm_x4(a1, sa1 + q * 32);                                      \
        ldm_x4(b0, sb0 + q * 32);                                      \
        ldm_x4(b1, sb1 + q * 32);                                      \
        mma16816(grp[0][0][0], a0, b0[0], b0[2]);                      \
        mma16816(grp[0][0][1], a0, b0[1], b0[3]);                      \
        mma16816(grp[0][1][0], a0, b1[0], b1[2]);                      \
        mma16816(grp[0][1][1], a0, b1[1], b1[3]);                      \
        mma16816(grp[1][0][0], a1, b0[0], b0[2]);                      \
        mma16816(grp[1][0][1], a1, b0[1], b0[3]);                      \
        mma16816(grp[1][1][0], a1, b1[0], b1[2]);                      \
        mma16816(grp[1][1][1], a1, b1[1], b1[3]);                      \
    }

    for (int t = 0; t + 1 < ng; ++t) {
        STAGE_X
        LOAD_X(KT)
        STAGE_W
        wp += wstep;
#pragma unroll
        for (int i = 0; i < 4; ++i) wpf[i] = wp[i * n];
        __syncthreads();
        MMA_TILE
        __syncthreads();
        FOLD
    }
    // ---- last group: everything is already in registers
    STAGE_X
    STAGE_W
    __syncthreads();
    MMA_TILE
    __syncthreads();
    FOLD
    __syncthreads();     // the staging buffers are reused by the epilogue
#undef STAGE_X
#undef LOAD_X
#undef STAGE_W
#undef MMA_TILE
#undef FOLD

    // ---- epilogue: warps 0-5 publish their k-half partials (four 16x16 blocks
    //      per warp), warps 6-11 add and store
    float* buf = reinterpret_cast<float*>(&sw[0][0]);
    const int r = lane >> 2;
    const int cl = 2 * tl;
    if (split == 0) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                float* f = buf + tile * 1024 + (a * 2 + b) * 256;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int c = h * 8 + cl;
                    f[r * 16 + c] = acc[a][b][h][0];
                    f[r * 16 + c + 1] = acc[a][b][h][1];
                    f[(r + 8) * 16 + c] = acc[a][b][h][2];
                    f[(r + 8) * 16 + c + 1] = acc[a][b][h][3];
                }
            }
    }
    __syncthreads();
    if (split == 1) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float* f = buf + tile * 1024 + (a * 2 + b) * 256;
                const int rowb = row0 + a * 16;
                const int colb = c0 + col0 + b * 16 + cl;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int c = h * 8 + cl;
                    const int cc = colb + h * 8;
                    const bool okc = (cc + 2 <= n);
#pragma unroll
                    for (int ro = 0; ro < 2; ++ro) {
                        const int rw = rowb + r + ro * 8;
                        if (rw >= m) continue;
                        const int e = (r + ro * 8) * 16 + c;
                        const __half2 o = __floats2half2_rn(acc[a][b][h][2 * ro] + f[e],
                                                            acc[a][b][h][2 * ro + 1] + f[e + 1]);
                        __half* dst = y + (size_t)rw * n;
                        if (okc) {
                            *((__half2*)(dst + cc)) = o;
                        } else if (cc < n) {
                            dst[cc] = __low2half(o);
                        }
                    }
                }
            }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
