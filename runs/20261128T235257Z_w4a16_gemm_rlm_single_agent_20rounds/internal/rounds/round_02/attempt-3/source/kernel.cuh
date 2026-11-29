
// W4A16 GEMM with m16n8k16 tensor cores. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int W4_GROUP = 128;  // weights per scale along k

// ---------------------------------------------------------------- prepare ----
// Repack so a warp reads 32 neighbouring output columns of one k-word contiguously:
//   packed_w[(k/8)*n + c]   = qweight[c*(k/8) + w]    (word-major)
//   packed_s[(k/128)*n + c] = scales[c*(k/128) + g]   (group-major)
__global__ void w4_repack_kernel(const unsigned int* __restrict__ qw, unsigned int* __restrict__ pw,
                                 const __half* __restrict__ sc, __half* __restrict__ ps,
                                 int n, int kw, int kg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * kw) {
        int c = idx / kw, w = idx - c * kw;
        pw[(size_t)w * n + c] = qw[idx];
    }
    if (idx < n * kg) {
        int c = idx / kg, g = idx - c * kg;
        ps[(size_t)g * n + c] = sc[idx];
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kw = k / 8, kg = k / W4_GROUP;
    const int total = n * kw;
    const int threads = 256;
    w4_repack_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(qweight, packed_w, scales, packed_s, n,
                                                                             kw, kg);
}

// ------------------------------------------------------------- main kernel ---
__device__ __forceinline__ unsigned int w4_nib2u(unsigned int v, unsigned int sel) {
    unsigned int t = __byte_perm(v, 0x64646464u, sel);
    __half2 h = *reinterpret_cast<__half2*>(&t);
    __half2 r = __hsub2(h, __float2half2_rn(1032.0f));  // nibble - 8, exact
    return *reinterpret_cast<unsigned int*>(&r);
}

__device__ __forceinline__ void mma_16816(float* d, unsigned int a0, unsigned int a1, unsigned int a2,
                                          unsigned int a3, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Simple, single-buffered variant: load one tile, sync, compute, repeat.
template <int BM, int BN, int BK, int WN>
__device__ __forceinline__ void w4_mma_body(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                            const __half* __restrict__ ps, __half* __restrict__ y,
                                            int m, int n, int k, char* smem) {
    constexpr int BKP = BK + 8;
    constexpr int WMR = BM / 16;
    constexpr int NW = WMR * WN;
    constexpr int NT = NW * 32;
    constexpr int NCW = BN / WN;
    constexpr int NT8 = NCW / 8;
    constexpr int NCH = BK / 8;
    constexpr int NAPT = BM * NCH / NT;
    constexpr int NWPT = BN * BK / 8 / NT;
    constexpr int SPLIT = W4_GROUP / BK;

    __half* sA = reinterpret_cast<__half*>(smem);
    __half* sB = sA + (size_t)BM * BKP;
    __half* sS = sB + (size_t)BN * BKP;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WMR;
    const int wn = warp / WMR;
    const int gid = lane >> 2, tg = lane & 3;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int S = k / BK;
    const int w_jw = (2 * tid) / BN, w_c = (2 * tid) % BN;

    float acc[NT8][4], gacc[NT8][4];
#pragma unroll
    for (int t = 0; t < NT8; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;

    for (int s = 0; s < S; ++s) {
        const int k0 = s * BK;
        __syncthreads();
        // x tile
        for (int i = 0; i < NAPT; ++i) {
            const int c = tid + i * NT;
            const int r = c / NCH, jc = c % NCH;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row0 + r < m) v = *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * k + k0 + jc * 8);
            *reinterpret_cast<uint4*>(sA + (size_t)r * BKP + jc * 8) = v;
        }
        // weight tile: nibble -> exact small integer, scale applied later in fp32
        for (int i = 0; i < NWPT / 2; ++i) {
            const int wi = 2 * tid + 2 * NT * i;
            const int jw = wi / BN, c = wi % BN;
            const uint2 R = *reinterpret_cast<const uint2*>(pw + (size_t)(k0 / 8 + jw) * n + col0 + c);
            uint4 v0, v1;
            {
                const unsigned int lo = R.x & 0x0F0F0F0Fu, hi = (R.x >> 4) & 0x0F0F0F0Fu;
                v0.x = w4_nib2u(lo, 0x4140u); v0.y = w4_nib2u(hi, 0x4140u);
                v0.z = w4_nib2u(lo, 0x4342u); v0.w = w4_nib2u(hi, 0x4342u);
            }
            {
                const unsigned int lo = R.y & 0x0F0F0F0Fu, hi = (R.y >> 4) & 0x0F0F0F0Fu;
                v1.x = w4_nib2u(lo, 0x4140u); v1.y = w4_nib2u(hi, 0x4140u);
                v1.z = w4_nib2u(lo, 0x4342u); v1.w = w4_nib2u(hi, 0x4342u);
            }
            __half* d = sB + (size_t)c * BKP + jw * 8;
            *reinterpret_cast<uint4*>(d) = v0;
            *reinterpret_cast<uint4*>(d + BKP) = v1;
        }
        if (tid < BN) sS[tid] = ps[(size_t)(k0 / W4_GROUP) * n + col0 + tid];
        __syncthreads();

        if ((s % SPLIT) == 0) {
#pragma unroll
            for (int t = 0; t < NT8; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) gacc[t][i] = 0.f;
        }
        const __half* arow = sA + (size_t)(wm * 16 + gid) * BKP + tg * 2;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            const int ko = kk * 16;
            const unsigned int a0 = *reinterpret_cast<const unsigned int*>(arow + ko);
            const unsigned int a1 = *reinterpret_cast<const unsigned int*>(arow + 8 * BKP + ko);
            const unsigned int a2 = *reinterpret_cast<const unsigned int*>(arow + ko + 8);
            const unsigned int a3 = *reinterpret_cast<const unsigned int*>(arow + 8 * BKP + ko + 8);
#pragma unroll
            for (int t = 0; t < NT8; ++t) {
                const __half* bp = sB + (size_t)(wn * NCW + t * 8 + gid) * BKP + tg * 2 + ko;
                const unsigned int b0 = *reinterpret_cast<const unsigned int*>(bp);
                const unsigned int b1 = *reinterpret_cast<const unsigned int*>(bp + 8);
                mma_16816(gacc[t], a0, a1, a2, a3, b0, b1);
            }
        }
        if ((s % SPLIT) == SPLIT - 1) {
            const __half* sp = sS + wn * NCW + tg * 2;
#pragma unroll
            for (int t = 0; t < NT8; ++t) {
                const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(sp + t * 8));
                acc[t][0] = fmaf(gacc[t][0], s2.x, acc[t][0]);
                acc[t][1] = fmaf(gacc[t][1], s2.y, acc[t][1]);
                acc[t][2] = fmaf(gacc[t][2], s2.x, acc[t][2]);
                acc[t][3] = fmaf(gacc[t][3], s2.y, acc[t][3]);
            }
        }
    }

    const int r_lo = row0 + wm * 16 + gid;
    const int c_lo = col0 + wn * NCW + tg * 2;
#pragma unroll
    for (int t = 0; t < NT8; ++t) {
        const int c = c_lo + t * 8;
        if (r_lo < m) {
            __half2 v = __floats2half2_rn(acc[t][0], acc[t][1]);
            *reinterpret_cast<unsigned int*>(y + (size_t)r_lo * n + c) = *reinterpret_cast<unsigned int*>(&v);
        }
        if (r_lo + 8 < m) {
            __half2 v = __floats2half2_rn(acc[t][2], acc[t][3]);
            *reinterpret_cast<unsigned int*>(y + (size_t)(r_lo + 8) * n + c) = *reinterpret_cast<unsigned int*>(&v);
        }
    }
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                  const __half* __restrict__ ps, __half* __restrict__ y,
                                  int m, int n, int k) {
    extern __shared__ char smem[];
    if (m <= 16)      w4_mma_body<16, 32, 64, 4>(x, pw, ps, y, m, n, k, smem);
    else if (m <= 32) w4_mma_body<32, 32, 64, 2>(x, pw, ps, y, m, n, k, smem);
    else              w4_mma_body<64, 64, 64, 2>(x, pw, ps, y, m, n, k, smem);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    int BM, BN, nt, smem;
    if (m <= 16)      { BM = 16; BN = 32; nt = 128; smem = (16 * 72 + 32 * 72 + 32) * 2; }
    else if (m <= 32) { BM = 32; BN = 32; nt = 128; smem = (32 * 72 + 32 * 72 + 32) * 2; }
    else              { BM = 64; BN = 64; nt = 256; smem = (64 * 72 + 64 * 72 + 64) * 2; }
    dim3 grid(n / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, nt, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
