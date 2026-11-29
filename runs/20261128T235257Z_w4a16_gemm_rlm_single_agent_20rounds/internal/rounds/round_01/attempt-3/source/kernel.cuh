
// W4A16 GEMM: int4 weights (one fp16 scale per 128 k), fp16 activations and output.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int W4_GROUP = 128;  // weights per scale along k

// ---------------------------------------------------------------- prepare ----
// Repack so a warp reads 32 neighbouring output columns of one k-word contiguously:
//   packed_w[(k/8)*n + c]  = qweight[c*(k/8) + w]   (word-major)
//   packed_s[(k/128)*n + c] = scales[c*(k/128) + g]  (group-major)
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
// Two packed bytes -> half2 holding (nibble + 1024), exactly representable in fp16;
// one exact hsub2 yields the small integers (nibble - 8).
__device__ __forceinline__ __half2 w4_nib2h2(unsigned int v, unsigned int sel) {
    unsigned int t = __byte_perm(v, 0x64646464u, sel);
    __half2 h = *reinterpret_cast<__half2*>(&t);
    return __hsub2(h, __float2half2_rn(1032.0f));
}

template <int BM, int BN, int BK, int R, int NT>
__device__ __forceinline__ void w4_gemm_body(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                             const __half* __restrict__ ps, __half* __restrict__ y,
                                             int m, int n, int k, char* smem) {
    constexpr int WSTRIDE = BK + 2;  // halves per column row of the weight tile (odd multiple of 2 -> no conflicts)
    float* xs = reinterpret_cast<float*>(smem);                          // [BK][BM] fp32, k-major
    __half* ws = reinterpret_cast<__half*>(smem + (size_t)BK * BM * 4);  // [BN][WSTRIDE]
    __half* sg = ws + (size_t)BN * WSTRIDE;                              // [BN] scales of the current group

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = warp * R;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    float acc[R];
#pragma unroll
    for (int i = 0; i < R; ++i) acc[i] = 0.f;

    constexpr int SPLIT = W4_GROUP / BK;  // k-stages per scale group
    const int ngroups = k / W4_GROUP;

    for (int g = 0; g < ngroups; ++g) {
        float gacc[R];
#pragma unroll
        for (int i = 0; i < R; ++i) gacc[i] = 0.f;

        for (int s = 0; s < SPLIT; ++s) {
            const int k0 = (g * SPLIT + s) * BK;
            __syncthreads();
            if (s == 0) {
                for (int c = tid; c < BN; c += NT) sg[c] = ps[(size_t)g * n + col0 + c];
            }
            // ---- x tile, fp32, k-major: xs[j][r] = x[row0+r][k0+j] (slot permutation is shared with ws) ----
            {
                constexpr int CH = BK / 8;
                for (int t = tid; t < BM * CH; t += NT) {
                    const int r = t % BM;
                    const int jc = t / BM;
                    const int j0 = jc * 8;
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (row0 + r < m) v = *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * k + k0 + j0);
                    const __half2* hh = reinterpret_cast<const __half2*>(&v);
                    // 4-byte slots of a word hold nibbles 0,2,1,3 then 4,6,5,7
                    float2 f0 = __half22float2(hh[0]);
                    float2 f1 = __half22float2(hh[1]);
                    float2 f2 = __half22float2(hh[2]);
                    float2 f3 = __half22float2(hh[3]);
                    xs[(j0 + 0) * BM + r] = f0.x;  xs[(j0 + 2) * BM + r] = f0.y;
                    xs[(j0 + 1) * BM + r] = f1.x;  xs[(j0 + 3) * BM + r] = f1.y;
                    xs[(j0 + 4) * BM + r] = f2.x;  xs[(j0 + 6) * BM + r] = f2.y;
                    xs[(j0 + 5) * BM + r] = f3.x;  xs[(j0 + 7) * BM + r] = f3.y;
                }
            }
            // ---- weight tile: ws[c][j] = (nibble - 8), exact small integers ----
            {
                constexpr int NW = BK / 8;
                const int kw0 = k0 >> 3;
                for (int t = tid; t < NW * BN; t += NT) {
                    const int jw = t / BN;
                    const int c = t - jw * BN;
                    const unsigned int word = pw[(size_t)(kw0 + jw) * n + col0 + c];
                    const unsigned int lo = word & 0x0F0F0F0Fu;
                    const unsigned int hi = (word >> 4) & 0x0F0F0F0Fu;
                    __half2 a = w4_nib2h2(lo, 0x4140u);  // nibbles 0,1
                    __half2 e = w4_nib2h2(hi, 0x4140u);  // nibbles 2,3
                    __half2 b = w4_nib2h2(lo, 0x4342u);  // nibbles 4,5
                    __half2 f = w4_nib2h2(hi, 0x4342u);  // nibbles 6,7
                    __half* row = ws + (size_t)c * WSTRIDE + jw * 8;
                    row[0] = __low2half(a);  row[1] = __high2half(a);
                    row[2] = __low2half(e);  row[3] = __high2half(e);
                    row[4] = __low2half(b);  row[5] = __high2half(b);
                    row[6] = __low2half(f);  row[7] = __high2half(f);
                }
            }
            __syncthreads();
            // ---- compute: warp owns R rows, lane owns one output column ----
            const __half* wrow = ws + (size_t)lane * WSTRIDE;
            #pragma unroll 8
            for (int j = 0; j < BK; ++j) {
                float xv[R];
                #pragma unroll
                for (int i4 = 0; i4 < R / 4; ++i4) {
                    float4 t4 = reinterpret_cast<const float4*>(xs + j * BM + r0)[i4];
                    xv[4 * i4 + 0] = t4.x; xv[4 * i4 + 1] = t4.y;
                    xv[4 * i4 + 2] = t4.z; xv[4 * i4 + 3] = t4.w;
                }
                const float wv = __half2float(wrow[j]);
                #pragma unroll
                for (int i = 0; i < R; ++i) gacc[i] = fmaf(xv[i], wv, gacc[i]);
            }
        }
        // one rounding to fp32 per 128-k group: only the accumulation order differs from exact
        const float sc = __half2float(sg[lane]);
#pragma unroll
        for (int i = 0; i < R; ++i) acc[i] = fmaf(gacc[i], sc, acc[i]);
    }

#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int rr = row0 + r0 + i;
        if (rr < m) y[(size_t)rr * n + col0 + lane] = __float2half_rn(acc[i]);
    }
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                  const __half* __restrict__ ps, __half* __restrict__ y,
                                  int m, int n, int k) {
    extern __shared__ char smem[];
    if (m <= 16)      w4_gemm_body<16, 32, 64, 8, 64>(x, pw, ps, y, m, n, k, smem);
    else if (m <= 32) w4_gemm_body<32, 32, 64, 8, 128>(x, pw, ps, y, m, n, k, smem);
    else              w4_gemm_body<64, 32, 64, 16, 128>(x, pw, ps, y, m, n, k, smem);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    constexpr int BN = 32, BK = 64;
    int BM, smem;
    if (m <= 16)      { BM = 16; smem = BK * 16 * 4 + BN * (BK + 2) * 2 + BN * 2; }
    else if (m <= 32) { BM = 32; smem = BK * 32 * 4 + BN * (BK + 2) * 2 + BN * 2; }
    else              { BM = 64; smem = BK * 64 * 4 + BN * (BK + 2) * 2 + BN * 2; }
    dim3 grid(n / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, 128, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
