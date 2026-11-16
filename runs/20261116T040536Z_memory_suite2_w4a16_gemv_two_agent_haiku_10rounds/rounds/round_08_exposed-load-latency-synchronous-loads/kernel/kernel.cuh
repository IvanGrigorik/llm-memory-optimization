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
constexpr int W4_STAGES = 3;              // x tile ring depth (cp.async)
constexpr int W4_MAX_KG = 128;            // max k/128 for k <= 16384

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

// 16-B cp.async global->shared; pred=false zero-fills the destination.
__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gmem_ptr), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// Each warp: 4 columns; lane l owns the 32-weight chunk l of each k-tile (one 16-B load per column).
// Weight tiles are prefetched two tiles ahead in registers and streamed with __ldcs. The block's scales
// (32 columns x k/128) are staged once into shared memory with coalesced loads, so the main loop issues no
// global scale loads. The x tile is streamed with cp.async through a 3-stage XOR-swizzled ring.
// Each weight is converted once and reused for all 4 rows. Warp shuffle reduce at the end.
// Change: the weight prefetch for tile t+2 is issued before the cp.async wait and barrier, so its
// DRAM requests start a barrier-length earlier and stay in flight through the sync.
__global__ void __launch_bounds__(W4_WARPS * 32, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    __shared__ __align__(16) uint4 xs[W4_STAGES][W4_ROWS][W4_KT / 8];
    __shared__ __align__(16) __half s_sc[W4_BLOCK_COLS * W4_MAX_KG];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * W4_ROWS;
    const int col_base = blockIdx.x * W4_BLOCK_COLS;
    const int col0 = col_base + warp * W4_COLS;
    const std::size_t kw = static_cast<std::size_t>(k) >> 3;
    const int kgi = k / W4_GROUP;
    const int NT = (k + W4_KT - 1) / W4_KT;

    const uint4* wrow[W4_COLS];
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c) {
        int col = col0 + c;
        if (col >= n) col = n - 1;  // out-of-range columns are computed but not written
        wrow[c] = reinterpret_cast<const uint4*>(qweight + static_cast<std::size_t>(col) * kw);
    }

    // Issue cp.async for x tile t into ring slot t % W4_STAGES (always commits one group).
    auto issue_x = [&](int t) {
        if (t < NT) {
            const int k0 = t * W4_KT;
            const int kt = (k - k0 < W4_KT) ? (k - k0) : W4_KT;
            const int st = t % W4_STAGES;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int q = tid + i * (W4_WARPS * 32);
                const int r = q >> 7;
                const int u = q & 127;
                const bool p = (row0 + r < m) && (u * 8 < kt);
                const __half* src = p ? x + static_cast<std::size_t>(row0 + r) * k + k0 + u * 8 : x;
                cp_async16(&xs[st][r][u ^ ((u >> 2) & 7)], src, p);
            }
        }
        cp_async_commit();
    };

    // Load weight registers for tile t (only the active lanes read).
    auto load_w = [&](int t, uint4 (&wv)[W4_COLS]) {
        if (t < NT) {
            const int k0 = t * W4_KT;
            const int kt = (k - k0 < W4_KT) ? (k - k0) : W4_KT;
            if (lane * 32 < kt) {
#pragma unroll
                for (int c = 0; c < W4_COLS; ++c) wv[c] = __ldcs(wrow[c] + (k0 >> 5) + lane);
            }
        }
    };

    // Stage the block's scales (contiguous: columns col_base..col_base+31) into shared memory once.
    const int s_cnt = W4_BLOCK_COLS * kgi;
    issue_x(0);
    issue_x(1);
    uint4 wc[W4_COLS], w1[W4_COLS], w2[W4_COLS];
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c) {
        wc[c] = make_uint4(0u, 0u, 0u, 0u);
        w1[c] = wc[c];
        w2[c] = wc[c];
    }
    load_w(0, wc);
    load_w(1, w1);

#pragma unroll 4
    for (int q = tid; q < s_cnt; q += W4_WARPS * 32) {
        const int cl = q / kgi;
        const int g = q - cl * kgi;
        int col = col_base + cl;
        if (col >= n) col = n - 1;
        s_sc[q] = scales[static_cast<std::size_t>(col) * kgi + g];
    }

    float acc[W4_COLS][W4_ROWS];
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) acc[c][r] = 0.0f;

    for (int t = 0; t < NT; ++t) {
        load_w(t + 2, w2);   // weight prefetch: independent of smem, issued before the barrier
        cp_async_wait<1>();  // x tile t has landed (tile t+1 may still be in flight)
        __syncthreads();     // scales staged; also guarantees everyone finished computing tile t-1
        issue_x(t + 2);      // reuses the slot of tile t-1

        const int k0 = t * W4_KT;
        const int kt = (k - k0 < W4_KT) ? (k - k0) : W4_KT;
        if (lane * 32 < kt) {
            const int st = t % W4_STAGES;
            float sc[W4_COLS];
#pragma unroll
            for (int c = 0; c < W4_COLS; ++c)
                sc[c] = __half2float(s_sc[(warp * W4_COLS + c) * kgi + (k0 >> 7) + (lane >> 2)]);

            float part[W4_COLS][W4_ROWS];
#pragma unroll
            for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
                for (int r = 0; r < W4_ROWS; ++r) part[c][r] = 0.0f;

            unsigned int wd[W4_COLS][4];
#pragma unroll
            for (int c = 0; c < W4_COLS; ++c) {
                wd[c][0] = wc[c].x;
                wd[c][1] = wc[c].y;
                wd[c][2] = wc[c].z;
                wd[c][3] = wc[c].w;
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pu = (4 * lane + j) ^ (lane & 7);
                float xf[W4_ROWS][8];
#pragma unroll
                for (int r = 0; r < W4_ROWS; ++r) w4_unpack8(xs[st][r][pu], xf[r]);
#pragma unroll
                for (int c = 0; c < W4_COLS; ++c) {
                    const unsigned int word = wd[c][j];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float wq = w4_nib((word >> (4 * i)) & 15u);  // once per weight
#pragma unroll
                        for (int r = 0; r < W4_ROWS; ++r)
                            part[c][r] = fmaf(xf[r][i], wq, part[c][r]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
                for (int r = 0; r < W4_ROWS; ++r) acc[c][r] = fmaf(sc[c], part[c][r], acc[c][r]);
        }

        // Rotate the weight register ring.
#pragma unroll
        for (int c = 0; c < W4_COLS; ++c) {
            wc[c] = w1[c];
            w1[c] = w2[c];
        }
    }

    // Drain any outstanding cp.async groups before exit.
    cp_async_wait<0>();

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
