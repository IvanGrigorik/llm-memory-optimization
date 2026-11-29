
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 80-column block tile: n=11008 gives exactly 138 blocks, one per SM.
// 640 threads = 20 warps; k tile = a whole 128-k group; ldmatrix/mma are PTX.
//
// Exact with one mma per k16: weights are staged as the exact integers (q-8)
// and a group accumulator is folded into the total every 128 k with the exact
// FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
//
// This round combines the two changes that each helped separately: both operand
// buffers are double buffered (one barrier per 128 k, staging overlapped with
// the tensor phase) AND each warp owns a 32x16 tile (two 16x16 accumulators
// sharing one B fragment, 24 B of ldmatrix traffic per output instead of 32).
// To keep 20 warps at that tile shape, each group's k range is split two ways
// across warp pairs (warps 0-9 take k16 steps 0-3, warps 10-19 steps 4-7); the
// two k-halves are summed once in the epilogue through the free weight stage.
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

#define CBLK 80
#define KT   128
#define LDX  136
#define NTHR 640
#define XSZ  (64 * LDX * 2)      // bytes per x stage
#define WSZ  (CBLK * LDX * 2)    // bytes per weight stage
#define SMEM (2 * XSZ + 2 * WSZ)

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
    cudaFuncSetAttribute((const void*)w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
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
    extern __shared__ __align__(16) __half smem[];
    __half* const sxb = smem;                       // [stage][row][kk]
    __half* const swb = smem + 2 * 64 * LDX;        // [stage][col][kk] = (q-8)

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int split = warp / 10;                    // which half of the group's k16 steps
    const int tile  = warp - split * 10;            // 2 row bands x 5 column bands
    const int row0  = (tile & 1) * 32;
    const int col0  = (tile >> 1) * 16;
    const int tl    = lane & 3;

    // four 16x8 accumulator quarters: [row half][column band]
    float acc[4][4], grp[4][4];
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[f][i] = 0.f; grp[f][i] = 0.f; }

    // ---- staging roles (clamped, so the loop stays branch free)
    const int dcl  = tid % CBLK;
    const int dwr  = tid / CBLK;                    // 0..7 -> word rows 2dwr, 2dwr+1
    const int xr   = tid >> 3;                      // x row 0..63 (threads 0..511)
    const int xj   = (tid & 7) * 8;
    const int dcol = (c0 + dcl < n) ? (c0 + dcl) : (n - 1);
    const int xrc  = (xr < m) ? xr : (m - 1);

    float4* const dx0 = (float4*)&sxb[xr * LDX + xj];
    float4* const dx1 = (float4*)&sxb[xr * LDX + 64 + xj];
    float4* const dw0 = (float4*)&swb[dcl * LDX + dwr * 16];
    float4* const dw1 = (float4*)&swb[dcl * LDX + dwr * 16 + 8];
    const __half* xp = x + (size_t)xrc * k + xj;
    const unsigned int* wp0 = pw + (size_t)(2 * dwr) * n + dcol;
    const unsigned int* wp1 = pw + (size_t)(2 * dwr + 1) * n + dcol;
    const long wstep = 16L * n;
    const int ng = k / KT;

    // ldmatrix bases: lane offset once, then per-stage / per-k constants
    const unsigned int lane_off = (unsigned int)(((lane & 15) * LDX + 8 * (lane >> 4)) * 2);
    const unsigned int koff = (unsigned int)(split * 128);   // 64 halves = 128 bytes
    const unsigned int sa0 = sm_addr(sxb) + lane_off + (unsigned int)(row0 * LDX * 2) + koff;
    const unsigned int sa1 = sa0 + 16 * LDX * 2;
    const unsigned int sb0 = sm_addr(swb) + lane_off + (unsigned int)(col0 * LDX * 2) + koff;

    // scale pairs of this lane's columns (bands 0 and 1 of its 16-column strip)
    const int cA = (c0 + col0 + 2 * tl < n - 1) ? (c0 + col0 + 2 * tl) : (n - 2);
    const int cB = (c0 + col0 + 8 + 2 * tl < n - 1) ? (c0 + col0 + 8 + 2 * tl) : (n - 2);
    const __half* spA = ps + (size_t)cA;
    const __half* spB = ps + (size_t)cB;

    unsigned int wpf0 = wp0[0], wpf1 = wp1[0];
    float4 nx0, nx1;
    if (xr < 64) {
        nx0 = *((const float4*)(xp));
        nx1 = *((const float4*)(xp + 64));
    }

#define FOLD                                                           \
    {                                                                  \
        const float2 sA = __half22float2(*((const __half2*)(spA)));     \
        const float2 sB = __half22float2(*((const __half2*)(spB)));     \
        _Pragma("unroll")                                              \
        for (int f = 0; f < 4; ++f) {                                  \
            const float2 s = (f & 1) ? sB : sA;                        \
            acc[f][0] += s.x * grp[f][0];                              \
            acc[f][1] += s.y * grp[f][1];                              \
            acc[f][2] += s.x * grp[f][2];                              \
            acc[f][3] += s.y * grp[f][3];                              \
            grp[f][0] = 0.f; grp[f][1] = 0.f; grp[f][2] = 0.f; grp[f][3] = 0.f; \
        }                                                              \
        spA += n; spB += n;                                            \
    }

#define BODY(READ, WRITE, WST, XST)                                    \
    {                                                                  \
        __half2 o0[4], o1[4];                                          \
        dequant_one(wpf0, o0);                                         \
        dequant_one(wpf1, o1);                                         \
        *(dw0 + (WRITE) * (WSZ / 16)) = *((float4*)o0);                \
        *(dw1 + (WRITE) * (WSZ / 16)) = *((float4*)o1);                \
        if (xr < 64) {                                                 \
            *(dx0 + (WRITE) * (XSZ / 16)) = nx0;                       \
            *(dx1 + (WRITE) * (XSZ / 16)) = nx1;                       \
            nx0 = *((const float4*)(xp + (XST)));                      \
            nx1 = *((const float4*)(xp + (XST) + 64));                 \
            xp += (XST);                                               \
        }                                                              \
        wpf0 = wp0[(WST)];                                             \
        wpf1 = wp1[(WST)];                                             \
        wp0 += (WST); wp1 += (WST);                                    \
        _Pragma("unroll")                                              \
        for (int q = 0; q < 4; ++q) {                                  \
            unsigned int a0[4], a1[4], b[4];                           \
            ldm_x4(a0, sa0 + (READ) * XSZ + q * 32);                   \
            ldm_x4(a1, sa1 + (READ) * XSZ + q * 32);                   \
            ldm_x4(b, sb0 + (READ) * WSZ + q * 32);                    \
            mma16816(grp[0], a0, b[0], b[2]);                          \
            mma16816(grp[1], a0, b[1], b[3]);                          \
            mma16816(grp[2], a1, b[0], b[2]);                          \
            mma16816(grp[3], a1, b[1], b[3]);                          \
        }                                                              \
        __syncthreads();                                               \
        FOLD                                                           \
    }

    // prologue: stage group 0 into stage 0
    {
        __half2 o0[4], o1[4];
        dequant_one(wpf0, o0);
        dequant_one(wpf1, o1);
        *dw0 = *((float4*)o0);
        *dw1 = *((float4*)o1);
        if (xr < 64) { *dx0 = nx0; *dx1 = nx1; }
        wpf0 = wp0[wstep];
        wpf1 = wp1[wstep];
        wp0 += wstep;
        wp1 += wstep;
        if (xr < 64) {
            nx0 = *((const float4*)(xp + KT));
            nx1 = *((const float4*)(xp + KT + 64));
            xp += KT;
        }
    }
    __syncthreads();

    for (int g = 0; g + 1 < ng; g += 2) {
        const long wA = (g + 2 < ng) ? wstep : 0L;
        const long wB = (g + 3 < ng) ? wstep : 0L;
        const int  xA = (g + 2 < ng) ? KT : 0;
        const int  xB = (g + 3 < ng) ? KT : 0;
        BODY(0, 1, wA, xA)
        BODY(1, 0, wB, xB)
    }
    if (ng & 1) {                       // odd group count: the last one sits in stage 0
        _Pragma("unroll")
        for (int q = 0; q < 4; ++q) {
            unsigned int a0[4], a1[4], b[4];
            ldm_x4(a0, sa0 + q * 32);
            ldm_x4(a1, sa1 + q * 32);
            ldm_x4(b, sb0 + q * 32);
            mma16816(grp[0], a0, b[0], b[2]);
            mma16816(grp[1], a0, b[1], b[3]);
            mma16816(grp[2], a1, b[0], b[2]);
            mma16816(grp[3], a1, b[1], b[3]);
        }
        __syncthreads();
        FOLD
    }
#undef BODY
#undef FOLD

    // ---- epilogue: warps 0-9 publish their k-half partials, warps 10-19 add
    //      and store (4 fragments of 16x8 per warp)
    float* buf = reinterpret_cast<float*>(swb);
    if (split == 0) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            // fragment f = [row half][column band]; store as a 16x8 block
            float* dstb = buf + tile * 512 + f * 128;
            const int rh = f >> 1, cb = f & 1;
            const int r = lane >> 2, c = 2 * (lane & 3);
            const int rb = row0 + rh * 16 + r;
            const int cbb = col0 + cb * 8 + c;
            dstb[r * 8 + c] = acc[f][0];
            dstb[r * 8 + c + 1] = acc[f][1];
            dstb[(r + 8) * 8 + c] = acc[f][2];
            dstb[(r + 8) * 8 + c + 1] = acc[f][3];
            (void)rb; (void)cbb;
        }
    }
    __syncthreads();
    if (split == 1) {
        const int r = lane >> 2;
        const int c = 2 * (lane & 3);
        const int rh = 0, cb = 0;
        (void)rh; (void)cb;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float* sb = buf + tile * 512 + f * 128;
            const int frh = f >> 1, fcb = f & 1;
            const int colb = c0 + col0 + fcb * 8 + c;
#pragma unroll
            for (int ro = 0; ro < 2; ++ro) {
                const int rw = row0 + frh * 16 + r + ro * 8;
                if (rw >= m) continue;
                const int e = (r + ro * 8) * 8 + c;
                const __half2 o = __floats2half2_rn(acc[f][2 * ro] + sb[e], acc[f][2 * ro + 1] + sb[e + 1]);
                __half* dst = y + (size_t)rw * n;
                if (colb + 2 <= n) {
                    *((__half2*)(dst + colb)) = o;
                } else if (colb < n) {
                    dst[colb] = __low2half(o);
                }
            }
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, SMEM, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
