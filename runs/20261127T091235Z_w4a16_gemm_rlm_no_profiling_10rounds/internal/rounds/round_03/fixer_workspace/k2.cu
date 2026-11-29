// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output). Only this file is editable.
// Built on the seed kernel with three strategies:
//  * Unvectorized loads: weights are read 16 B per thread (one uint4 = 32 nibbles = 4 scale groups) so a warp issue
//    covers 512 B of contiguous weights, and the x tile is staged with 16 B stores/lane.
//  * Missing reuse: the block's BM x k x tile stays in shared memory for the whole k loop and is reused by all BN
//    output columns, while each weight vector is reused by all BM rows held in registers.
//  * Global atomics / cross-block exchange: exact hierarchical reduction - warp shuffles -> shared memory -> one
//    atomicAdd of an FP32 partial per (row, column), with split-k across blocks. The final FP16 output is therefore a
//    single rounding of an FP32 total, so the atomics' order does not matter.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int BM = 8;           // y rows per block
constexpr int BN = 128;         // y columns per block
constexpr int THREADS = 256;
constexpr int NWARP = THREADS / 32;
constexpr int KC = 32;          // k values per uint4 weight vector (4 scale groups of 8 nibbles)
constexpr int BK = 128;         // k chunk = one scale group
constexpr int PAD = 8;          // shared x row padding in halves

__device__ __forceinline__ float nib2f(unsigned int q, int j, float sc) {
    return static_cast<float>(static_cast<int>((q >> (8 * j)) & 15u) - 8) * sc;
}

__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ W,
                                                             const __half* __restrict__ S,
                                                             __half* __restrict__ y, int rows, int n, int k,
                                                             int splitK) {
    __shared__ __half sx[BM * (BK + PAD)];          // the block's BM x k x in halves
    __shared__ __half red[NWARP * BM * BN];         // per-warp partials before the atomic publish

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cg = lane >> 3;                       // 4 column groups of 32 columns
    const int la = lane & 7;                        // 8 lanes per group, 4 columns each
    const int ql = lane & 3;                        // 4 halves per lane
    const int nvec = k >> 5;                        // uint4 weight vectors per column

    {   // stage the whole x block once: BM rows x k halves, 16 B per store, zero fill past `rows`
        const int vpr = k >> 3;                     // uint4 per x row
        const int nv = BM * vpr;
        for (int v = tid; v < nv; v += THREADS) {
            const int r = v / vpr, kk = (v - r * vpr) << 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < rows) val = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(r) * k + kk);
            reinterpret_cast<uint4*>(&sx[r * (BK + PAD) + kk])[0] = val;
        }
    }

    float4 acc[BM];
#pragma unroll
    for (int i = 0; i < BM; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);

    const __half* sbase = S + static_cast<std::size_t>(blockIdx.x * BN + cg * 32 + la * 4) * (k / W4_GROUP);
    const unsigned int* wblk = W + static_cast<std::size_t>(blockIdx.x * BN) * nvec;  // 16 B aligned column block
    const int kv_end = blockIdx.y * nvec + nvec;    // this block's k slice (split-k along blockIdx.y)
    const int kend = kv_end * KC;                   // last k value of this block's slice
    const int grp16 = 4 * ql;                       // lane's 16 B window = 4 columns x 4 consecutive words

    float xv[4];                                    // 4 x values, one per column accumulator
    __half sw[16][4];                               // this lane's 4 weights, interleaved so uint2 reads pick a k value
    __syncthreads();

    #pragma unroll 1
    for (int node0 = blockIdx.y * nvec + warp; node0 < kv_end; node0 += NWARP) {
        // (A) four 16 B weight windows per warp: a warp reads a contiguous 512 B run, then each lane keeps its columns
        uint4 q[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int node_v = node0 + v;                       // 4 consecutive k vectors, same for all lanes
            q[v] = *reinterpret_cast<const uint4*>(wblk + grp16 * nvec + node_v);  // 4 columns x 4 words
        }
        // (B) row of the block this warp accumulates into (4 k values per lane, rows alternate)
        int ro = (tid * 4) >> 7;

        // (C) nibbles -> scaled floats -> halves, interleaved by lane so the k step reads one uint2
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float sc = __half2float(sbase[((node0 + v) * KC) >> 7]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = (4 * v + ql) & 15;
                sw[e][0] = __float2half_rn(nib2f(q[v].x, j, sc));
                sw[e][1] = __float2half_rn(nib2f(q[v].y, j, sc));
                sw[e][2] = __float2half_rn(nib2f(q[v].z, j, sc));
                sw[e][3] = __float2half_rn(nib2f(q[v].w, j, sc));
            }
        }
        __syncwarp();
        // (D) k step of 4 values
#pragma unroll 1
        for (int kk = node0 * KC - ql * 4; kk < kend; kk += 4) {
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&sx[ro * (BK + PAD) + (kk & 127)]));
            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&sx[ro * (BK + PAD) + (kk & 127) + 2]));
            xv[0] = lo.x; xv[1] = lo.y; xv[2] = hi.x; xv[3] = hi.y;
            const int e = (kk >> 2) & 15;
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&sw[e][0]));
            const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&sw[e][2]));
            acc[ro].x = fmaf(xv[0], w0.x, acc[ro].x);
            acc[ro].y = fmaf(xv[1], w0.y, acc[ro].y);
            acc[ro].z = fmaf(xv[2], w1.x, acc[ro].z);
            acc[ro].w = fmaf(xv[3], w1.y, acc[ro].w);
        }
        ro ^= 1;
        __syncwarp();
    }

    // ---- exact hierarchical reduction: 2-lane pairs -> warp leader -> shared -> one atomic ----
    // lane l holds rows 2*grp .. 2*grp+1 of its 4 columns in acc[..] at entries 4*grp + hlf
    const int grp = (lane >> 1) & 3;                // 4 groups of 2 lanes -> rows 0..7
    const int hlf = lane & 1;
    const int own = 4 * grp + hlf;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float4 v = acc[own];
        const float mine = (e == 0) ? v.x : (e == 1) ? v.y : (e == 2) ? v.z : v.w;
        const float t = mine + __shfl_xor_sync(0xffffffffu, mine, 1);   // both lanes get the pair sum
        if (hlf == 0)                               // 8 lane leaders hold rows 0..7 of their 4 columns
            red[2 * grp * BN + cg * 32 + la * 4 + e] = __float2half_rn(t);
    }
    __syncthreads();

    // combine the NWARP warp partials and publish: one atomic float add per (row, column)
    if (warp == 0) {
        for (int i = lane; i < BM * BN; i += 32) {
            const int r = i / BN, cc = i - r * BN;
            float s = 0.f;
#pragma unroll
            for (int w = 1; w < NWARP; ++w) s += __half2float(red[(w * BM + r) * BN + cc]);
            if (s != 0.f)
                atomicAdd(reinterpret_cast<float*>(y) + (static_cast<std::size_t>(blockIdx.x * BN + cc) << 1), s);
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

// 8-row tiles visit y; split-k = 2 blocks along k when the row count is small (m = 1 and 16).
inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int gx = (n + BN - 1) / BN;
    for (int r0 = 0; r0 < m; r0 += BM) {
        const int rows = (m - r0 < BM) ? (m - r0) : BM;
        const int gy = (rows <= 16) ? 2 : 1;
        w4a16_gemm_kernel<<<dim3(gx, gy), THREADS, 0, stream>>>(
            x + static_cast<std::size_t>(r0) * k, packed_w, packed_s, y + static_cast<std::size_t>(r0) * n, rows, n, k,
            gy);
    }
}
