#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int W4_WARPS = 8;               // warps per block
constexpr int W4_COLS = 4;                // output columns per warp (x tile reused across them)
constexpr int W4_ROWS = 4;                // rows per block
constexpr int W4_KT = 1024;               // k per tile: 32 chunks of 32 weights, one chunk per lane
constexpr int W4_BLOCK_COLS = W4_WARPS * W4_COLS;

// Returns float(nib - 8) exactly for nib in [0, 15].
__device__ __forceinline__ float w4_nib(unsigned int nib) {
    return __uint_as_float(0x4B000000u | nib) - 8388616.0f;
}

// Unpack 8 fp16 values (one uint4) to float.
__device__ __forceinline__ void w4_unpack8(uint4 v, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// Async 16-B global->shared copy; pred=false zero-fills.
__device__ __forceinline__ void w4_cp_async16(void* smem, const void* gmem, bool pred) {
    const unsigned int s = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(sz));
}

struct W4Tile {
    uint4 w[W4_COLS];
    float s[W4_COLS];
};

// Each warp: 4 columns; lane l owns the 32-weight chunk l of each k-tile (one 16-B load per column).
// x tiles are double-buffered in XOR-swizzled shared memory via cp.async; weights and scales for the
// next tile are loaded into registers before the current tile is computed (one tile in flight).
// One __syncthreads per tile. Partial sums per chunk are scaled once by the group scale.
__global__ void __launch_bounds__(W4_WARPS * 32, 3)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    __shared__ __align__(16) uint4 xs[2][W4_ROWS][W4_KT / 8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * W4_ROWS;
    const int col0 = blockIdx.x * W4_BLOCK_COLS + warp * W4_COLS;
    const std::size_t kw = static_cast<std::size_t>(k) >> 3;
    const std::size_t kg = static_cast<std::size_t>(k) / W4_GROUP;
    const int nt = (k + W4_KT - 1) / W4_KT;

    const uint4* wrow[W4_COLS];
    const __half* srow[W4_COLS];
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c) {
        int col = col0 + c;
        if (col >= n) col = n - 1;  // out-of-range columns are computed but not written
        wrow[c] = reinterpret_cast<const uint4*>(qweight + static_cast<std::size_t>(col) * kw);
        srow[c] = scales + static_cast<std::size_t>(col) * kg;
    }

    float acc[W4_COLS][W4_ROWS];
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) acc[c][r] = 0.0f;

    // Async copy of x tile t (4 rows x 1024 k) into buffer b.
    auto issue_x = [&](int t, int b) {
        const int k0 = t * W4_KT;
        const int kt = (k - k0 < W4_KT) ? (k - k0) : W4_KT;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = tid + i * (W4_WARPS * 32);
            const int r = q >> 7;
            const int u = q & 127;
            const bool pred = (row0 + r < m) && (u * 8 < kt);
            const __half* src = pred ? (x + static_cast<std::size_t>(row0 + r) * k + k0 + u * 8) : x;
            w4_cp_async16(&xs[b][r][u ^ ((u >> 2) & 7)], src, pred);
        }
    };

    // Load weights and scales of tile t into registers.
    auto load_w = [&](int t, W4Tile& T) {
        const int k0 = t * W4_KT;
        const int kt = (k - k0 < W4_KT) ? (k - k0) : W4_KT;
        if (lane * 32 < kt) {
#pragma unroll
            for (int c = 0; c < W4_COLS; ++c) {
                T.w[c] = wrow[c][(k0 >> 5) + lane];
                T.s[c] = __half2float(srow[c][(k0 >> 7) + (lane >> 2)]);
            }
        }
    };

    // Compute tile with weights T against x buffer b.
    auto compute = [&](const W4Tile& T, int b, int kt) {
        if (lane * 32 >= kt) return;
        float part[W4_COLS][W4_ROWS];
#pragma unroll
        for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
            for (int r = 0; r < W4_ROWS; ++r) part[c][r] = 0.0f;

        unsigned int wd[W4_COLS][4];
#pragma unroll
        for (int c = 0; c < W4_COLS; ++c) {
            wd[c][0] = T.w[c].x;
            wd[c][1] = T.w[c].y;
            wd[c][2] = T.w[c].z;
            wd[c][3] = T.w[c].w;
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pu = (4 * lane + j) ^ (lane & 7);
#pragma unroll
            for (int r = 0; r < W4_ROWS; ++r) {
                float xf[8];
                w4_unpack8(xs[b][r][pu], xf);
#pragma unroll
                for (int c = 0; c < W4_COLS; ++c) {
                    const unsigned int word = wd[c][j];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float wq = w4_nib((word >> (4 * i)) & 15u);
                        part[c][r] = fmaf(xf[i], wq, part[c][r]);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
            for (int r = 0; r < W4_ROWS; ++r) acc[c][r] = fmaf(T.s[c], part[c][r], acc[c][r]);
    };

    // Prologue: tile 0.
    W4Tile cur, nxt;
    issue_x(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    load_w(0, cur);

    for (int t = 0; t < nt; ++t) {
        const int b = t & 1;
        const int k0 = t * W4_KT;
        const int kt = (k - k0 < W4_KT) ? (k - k0) : W4_KT;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();  // x tile t visible; buffer b^1 free (last read in iteration t-1)
        if (t + 1 < nt) {
            issue_x(t + 1, b ^ 1);
            load_w(t + 1, nxt);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        compute(cur, b, kt);
        cur = nxt;
    }

    // Warp reduction of each accumulator.
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) {
            float v = acc[c][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[c][r] = v;
        }

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < W4_COLS; ++c) {
            const int col = col0 + c;
            if (col < n) {
#pragma unroll
                for (int r = 0; r < W4_ROWS; ++r) {
                    const int row = row0 + r;
                    if (row < m) y[static_cast<std::size_t>(row) * n + col] = acc[c][r];
                }
            }
        }
    }
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + W4_BLOCK_COLS - 1) / W4_BLOCK_COLS, (m + W4_ROWS - 1) / W4_ROWS);
    w4a16_gemv_kernel<<<grid, W4_WARPS * 32, 0, stream>>>(x, qweight, scales, y, m, n, k);
}
