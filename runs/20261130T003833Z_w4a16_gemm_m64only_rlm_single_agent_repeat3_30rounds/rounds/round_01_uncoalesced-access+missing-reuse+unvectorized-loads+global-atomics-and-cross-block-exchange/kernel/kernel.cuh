
// W4A16 GEMM: y[m][n] = x[m][k] * dequant(qweight)[n][k]^T
// v1: repack weights into 64-column tiles (k-major, coalesced), then a shared-memory
// tiled FFMA GEMM: 4x8 register tiles, BK=32 stages, split-K over 4 blocks with fp32 atomics.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

constexpr int BN     = 64;   // output columns per block
constexpr int BK     = 32;   // k values per shared stage
constexpr int NTHR   = 128;  // threads per block
constexpr int SPLITK = 4;    // split-K blocks
constexpr int TM     = 4;    // rows per thread
constexpr int TN     = 8;    // cols per thread
constexpr int SXP    = 68;   // padded float stride of sx (16B aligned, low bank conflict)
constexpr int SWP    = 68;   // padded float stride of sw
constexpr int BPSM   = 5;    // blocks per SM

// Repack: pw[tile][word][lane] = qweight[tile*BN+lane][word]; ps[tile][g][lane] = scales[...]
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
    __shared__ float sx[BK][SXP];
    __shared__ float sw[BK][SWP];

    const int tile = blockIdx.x;
    const int sp   = blockIdx.y;
    const int col0 = tile * BN;
    const int nw   = k >> 3;
    const int ng   = k / W4_GROUP;
    const int kper = k / SPLITK;
    const int kb0  = sp * kper;

    const int tid = threadIdx.x;
    const int cg  = tid >> 4;   // 0..7   column group
    const int rg  = tid & 15;   // 0..15  row group
    const int r0  = rg * TM;
    const int c0  = cg * TN;

    float a[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) a[i][j] = 0.0f;

    const unsigned int* __restrict__ pw = packed_w + (size_t)tile * nw * BN;
    const __half*       __restrict__ ps = packed_s + (size_t)tile * ng * BN;

    const int lrow  = tid & 7;    // x load: row within group of 8
    const int lkq   = tid >> 3;   // x load: half2 index in row (0..15)
    const int wcol  = tid & 63;   // weight load: lane
    const int whalf = tid >> 6;   // weight load: which half of BK

    for (int kb = kb0; kb < kb0 + kper; kb += BK) {
        __syncthreads();

        // ---- stage x: 64 rows x BK halves -> sx[kk][row] (float)
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int row = lrow + 8 * it;
            const int rs  = row < m ? row : m - 1;
            const __half2 h = *reinterpret_cast<const __half2*>(x + (size_t)rs * k + kb + 2 * lkq);
            const float2 f = __half22float2(h);
            sx[2 * lkq][row]     = f.x;
            sx[2 * lkq + 1][row] = f.y;
        }

        // ---- stage dequantized weights -> sw[kk][col]
        {
            const int w0 = kb >> 3;
            const int kbase = 16 * whalf;
            const int cc = col0 + wcol;
            const float sc = (cc < n) ? __half2float(ps[(kb / W4_GROUP) * BN + wcol]) : 0.0f;
            const unsigned int wa = pw[(size_t)(w0 + 2 * whalf) * BN + wcol];
            const unsigned int wb = pw[(size_t)(w0 + 2 * whalf + 1) * BN + wcol];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = (int)((wa >> (4 * j)) & 15u) - 8;
                sw[kbase + j][wcol] = (float)v * sc;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v = (int)((wb >> (4 * j)) & 15u) - 8;
                sw[kbase + 8 + j][wcol] = (float)v * sc;
            }
        }

        __syncthreads();

        // ---- 4x8 register-tiled FMA
        #pragma unroll 8
        for (int kk = 0; kk < BK; ++kk) {
            const float4 xv4 = *reinterpret_cast<const float4*>(&sx[kk][r0]);
            const float4 wv4a = *reinterpret_cast<const float4*>(&sw[kk][c0]);
            const float4 wv4b = *reinterpret_cast<const float4*>(&sw[kk][c0 + 4]);
            const float xv[TM] = {xv4.x, xv4.y, xv4.z, xv4.w};
            const float wv[TN] = {wv4a.x, wv4a.y, wv4a.z, wv4a.w, wv4b.x, wv4b.y, wv4b.z, wv4b.w};
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    a[i][j] = fmaf(xv[i], wv[j], a[i][j]);
        }
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = r0 + i;
        if (row >= m) break;
        float* dst = accbuf + (size_t)row * n + col0 + c0;
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            if (col0 + c0 + j < n) atomicAdd(dst + j, a[i][j]);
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
    const size_t need = (size_t)n * 64 * sizeof(float);
    if (need > g_acc_cap) {
        if (g_acc) cudaFree(g_acc);
        cudaMalloc(&g_acc, need);
        g_acc_cap = need;
    }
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
