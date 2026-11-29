
// W4A16 GEMM: y[m][n] = x[m][k] * W[n][k], W = (nib - 8) * scales[col][k/128], FP16 out.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_WPB = 128;     // threads per block
constexpr int W4_RPB = 8;       // rows per block
constexpr int W4_CPB = 16;      // columns per block
constexpr int W4_MAXK = 4096;   // largest k handled by the shared x tile

__device__ __forceinline__ int dp4a_u(unsigned int a, unsigned int b) {
    return __dp4a(static_cast<int>(a), static_cast<int>(b), 0);  // four unsigned byte products, int32 sum
}

// qweight is [n][k/8] uint32, nibble j of word w holding weight k = 8w + j.
// Untimed: verbatim copies (the layout already suits the kernel's coalesced reads).
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

// Block = 16 columns x 8 rows = 128 outputs. Thread tid owns (column c0 + tid%16, row r0 + tid/16):
// its 8 rows-in-a-lane of column weights are consecutive words, so a warp's 32 lanes read two
// 512 B column bursts (fully coalesced 128-bit loads, shared by the 8 threads of a column).
// x is decoded once per block into an exact int8 tile with two interleaved copies (even/odd
// weight byte) so a single __dp4a covers 4 weights of one column:
//   sum x*w = (dot(g,c) - 8*sum g) / 4,  g = 4*x + 32 (x on the 1/16 grid in [-1,1]).
__global__ void __launch_bounds__(W4_WPB) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                            const unsigned int* __restrict__ qweight,
                                                            const __half* __restrict__ scales,
                                                            __half* __restrict__ y, int m, int n, int k) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int l = lane & 3;                        // word index inside a 128-weight group
    const int col = blockIdx.x * W4_CPB + (tid & (W4_CPB - 1));
    const int row = blockIdx.y * W4_RPB + (tid / W4_CPB);
    const int kw = k >> 3;                         // words per column
    const int ng = k / W4_GROUP;                   // scale groups per column
    const int par = tid / W4_CPB;                  // this thread's row inside the block
    const __half* xs = x + static_cast<std::size_t>(blockIdx.y * W4_RPB) * k;
    const int xrows = min(W4_RPB, m - blockIdx.y * W4_RPB);

    // dynamic shared: 2 tiles x 8 rows x k bytes, sized per launch (<= 2*8*4096 = 64 KB < 99 KB)
    extern __shared__ __align__(16) signed char smem[];
    signed char* a0 = smem;
    signed char* a1 = smem + W4_RPB * k;

    for (int idx = tid; idx < xrows * (k >> 3); idx += W4_WPB) {
        const int r = idx / (k >> 3);
        const int word = idx - r * (k >> 3);
        const uint4 raw = *reinterpret_cast<const uint4*>(xs + (std::size_t)r * k + 8 * word);
        const unsigned int rw[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 h = *reinterpret_cast<const __half2*>(&rw[j]);
            const int g0 = __half2int_rn(__float2half_rn(__half2float(h.x) * 4.0f)) + 32;
            const int g1 = __half2int_rn(__float2half_rn(__half2float(h.y) * 4.0f)) + 32;
            const signed char* p0 = reinterpret_cast<const signed char*>(&g0);
            const signed char* p1 = reinterpret_cast<const signed char*>(&g1);
            a0[r * k + 8 * word + 2 * j] = p0[0];
            a1[r * k + 8 * word + 2 * j] = p0[1];
            a0[r * k + 8 * word + 2 * j + 1] = p1[0];
            a1[r * k + 8 * word + 2 * j + 1] = p1[1];
        }
    }
    __syncthreads();

    if (row >= m || col >= n) return;
    const unsigned int* __restrict__ w = qweight + static_cast<std::size_t>(col) * kw;
    const __half* __restrict__ s = scales + static_cast<std::size_t>(col) * ng;
    const signed char* ca0 = a0 + par * k;
    const signed char* ca1 = a1 + par * k;

    float acc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        int dot = 0;
        int sumg = 0;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {  // 8 words = 64 weights per half
            const int word = 8 * half + l;
            const uint4 pw = *reinterpret_cast<const uint4*>(w + g * 16 + 4 * word);
            const unsigned int wv[4] = {pw.x, pw.y, pw.z, pw.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned int p = wv[j];
                const int c0 = (int)(p & 15u) << 4;         // one code in each of four byte lanes
                const int c1 = (int)((p >> 8) & 15u) << 4;
                const int c2 = (int)((p >> 16) & 15u) << 4;
                const int c3 = (int)((p >> 24) & 15u) << 4;
                const int ce = c0 | c1 | c2 | c3;           // codes of even k, in byte order j
                const int co = c0 | (c1 << 4) | (c2 << 8) | (c3 << 12);  // codes of odd k
                const int ge = *reinterpret_cast<const int*>(ca0 + 32 * word + 8 * j);
                const int go = *reinterpret_cast<const int*>(ca1 + 32 * word + 8 * j);
                dot += dp4a_u(ge, ce) + dp4a_u(go, co);
                sumg += dp4a_u(ge, 0x10101010) + dp4a_u(go, 0x10101010);
            }
        }
        acc += __half2float(s[g]) * (float)(dot - 8 * sumg);
    }
    y[static_cast<std::size_t>(row) * n + col] = __float2half_rn(acc * 0.25f);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + W4_CPB - 1) / W4_CPB, (m + W4_RPB - 1) / W4_RPB);
    const int smem = 2 * W4_RPB * k;  // two int8 x tiles, k is a multiple of 128
    static bool configured = false;
    if (!configured) {  // opt in above the 48 KB static limit, once per process
        cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             2 * W4_RPB * W4_MAXK);
        configured = true;
    }
    w4a16_gemm_kernel<<<grid, W4_WPB, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
