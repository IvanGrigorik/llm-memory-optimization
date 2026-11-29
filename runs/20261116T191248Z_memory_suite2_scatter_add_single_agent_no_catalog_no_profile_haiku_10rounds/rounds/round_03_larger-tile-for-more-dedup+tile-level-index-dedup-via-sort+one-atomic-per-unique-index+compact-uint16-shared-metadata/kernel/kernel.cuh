// Scatter-add (embedding-bag backward). Tile-level dedup: each block sorts 4096 indices in shared
// memory, records the start of each equal-index run, sums each run's grad rows per warp in registers,
// and issues one coalesced atomic per (unique index, column) instead of one per row.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;   // row width
constexpr int SA_TILE = 4096; // rows per block
constexpr int SA_BT = 256;    // threads per block
constexpr int SA_WARPS = SA_BT / 32;

__global__ void __launch_bounds__(SA_BT)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                   float* __restrict__ table, long long n) {
    __shared__ unsigned long long keys[SA_TILE];  // (index << 32) | local row, sorted
    __shared__ uint16_t seg_start[SA_TILE];       // starts of equal-index runs (unordered)
    __shared__ int nseg;
    __shared__ float4 sbuf[SA_WARPS][32];         // per-warp 128-float accumulator

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long base = static_cast<long long>(blockIdx.x) * SA_TILE;
    const int cnt = static_cast<int>((n - base) < SA_TILE ? (n - base) : SA_TILE);

    if (tid == 0) nseg = 0;
    for (int i = tid; i < SA_TILE; i += SA_BT) {
        keys[i] = (i < cnt) ? ((static_cast<unsigned long long>(static_cast<unsigned>(index[base + i])) << 32) |
                               static_cast<unsigned>(i))
                            : ~0ULL;
    }
    __syncthreads();

    // bitonic sort ascending
    for (int k = 2; k <= SA_TILE; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < SA_TILE; i += SA_BT) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const unsigned long long a = keys[i], b = keys[ixj];
                    const bool up = ((i & k) == 0);
                    if ((a > b) == up) { keys[i] = b; keys[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }

    // run leaders -> compact via warp ballot (order irrelevant; ends found by scanning)
    for (int i0 = 0; i0 < SA_TILE; i0 += SA_BT) {
        const int i = i0 + tid;
        bool leader = false;
        if (i < cnt) {
            const unsigned hi = static_cast<unsigned>(keys[i] >> 32);
            leader = (i == 0) || (static_cast<unsigned>(keys[i - 1] >> 32) != hi);
        }
        const unsigned m = __ballot_sync(0xffffffffu, leader);
        const int cntw = __popc(m);
        const int pre = __popc(m & ((1u << lane) - 1u));
        int wb = 0;
        if (lane == 0 && cntw) wb = atomicAdd(&nseg, cntw);
        wb = __shfl_sync(0xffffffffu, wb, 0);
        if (leader) seg_start[wb + pre] = static_cast<uint16_t>(i);
    }
    __syncthreads();

    const int ns = nseg;
    for (int s = warp; s < ns; s += SA_WARPS) {
        const int a = seg_start[s];
        const unsigned idx = static_cast<unsigned>(keys[a] >> 32);
        int b = a + 1;
        while (b < cnt && static_cast<unsigned>(keys[b] >> 32) == idx) ++b;

        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        int p = a;
        for (; p + 4 <= b; p += 4) {
            const unsigned r0 = static_cast<unsigned>(keys[p] & 0xffffffffULL);
            const unsigned r1 = static_cast<unsigned>(keys[p + 1] & 0xffffffffULL);
            const unsigned r2 = static_cast<unsigned>(keys[p + 2] & 0xffffffffULL);
            const unsigned r3 = static_cast<unsigned>(keys[p + 3] & 0xffffffffULL);
            const float4 v0 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(base + r0) * SA_DIM)[lane];
            const float4 v1 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(base + r1) * SA_DIM)[lane];
            const float4 v2 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(base + r2) * SA_DIM)[lane];
            const float4 v3 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(base + r3) * SA_DIM)[lane];
            acc.x += (v0.x + v1.x) + (v2.x + v3.x);
            acc.y += (v0.y + v1.y) + (v2.y + v3.y);
            acc.z += (v0.z + v1.z) + (v2.z + v3.z);
            acc.w += (v0.w + v1.w) + (v2.w + v3.w);
        }
        for (; p < b; ++p) {
            const unsigned r0 = static_cast<unsigned>(keys[p] & 0xffffffffULL);
            const float4 v0 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(base + r0) * SA_DIM)[lane];
            acc.x += v0.x; acc.y += v0.y; acc.z += v0.z; acc.w += v0.w;
        }
        sbuf[warp][lane] = acc;
        __syncwarp();
        const float* sf = reinterpret_cast<const float*>(sbuf[warp]);
        float* t = table + static_cast<std::size_t>(idx) * SA_DIM;
#pragma unroll
        for (int k = 0; k < 4; ++k) atomicAdd(&t[lane + 32 * k], sf[lane + 32 * k]);
        __syncwarp();
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;
    const long long blocks = (n + SA_TILE - 1) / SA_TILE;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), SA_BT, 0, stream>>>(grad, index, table, n);
}
