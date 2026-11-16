// Round 1: warp-per-row scatter-add.
//  - one index load per row (broadcast) instead of one per element
//  - coalesced 128-B scalar loads / 128-B contiguous atomics (16 sectors per row, fully packed)
//  - 4-row unroll per warp for memory-level parallelism (baseline had ~1 load in flight per warp)
//  - __ldcs streaming loads so the grad stream does not evict the table/index from L2
//  - custom vectorized zero kernel instead of cudaMemsetAsync
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;   // row width in floats

// ---- table clear -------------------------------------------------------
__global__ void sa_zero_vec_kernel(float4* __restrict__ t4, long long n4) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long s = static_cast<long long>(gridDim.x) * blockDim.x;
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (; i < n4; i += s) t4[i] = z;
}

__global__ void sa_zero_scalar_kernel(float* __restrict__ t, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long s = static_cast<long long>(gridDim.x) * blockDim.x;
    for (; i < n; i += s) t[i] = 0.f;
}

// ---- main kernel ------------------------------------------------------
__global__ __launch_bounds__(256) void scatter_add_kernel(const float* __restrict__ grad,
                                                          const int* __restrict__ index,
                                                          float* __restrict__ table,
                                                          long long n) {
    const int lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    const long long gw = static_cast<long long>(blockIdx.x) * wpb + (threadIdx.x >> 5);
    const long long gstride = static_cast<long long>(gridDim.x) * wpb;
    const long long ng = n >> 2;   // groups of 4 rows

    for (long long g = gw; g < ng; g += gstride) {
        const long long row = g << 2;
        const int i0 = index[row + 0];
        const int i1 = index[row + 1];
        const int i2 = index[row + 2];
        const int i3 = index[row + 3];

        const float* p = grad + row * SA_DIM + lane;
        const float a0 = __ldcs(p + 0);
        const float a1 = __ldcs(p + 32);
        const float a2 = __ldcs(p + 64);
        const float a3 = __ldcs(p + 96);
        const float b0 = __ldcs(p + 128);
        const float b1 = __ldcs(p + 160);
        const float b2 = __ldcs(p + 192);
        const float b3 = __ldcs(p + 224);
        const float c0 = __ldcs(p + 256);
        const float c1 = __ldcs(p + 288);
        const float c2 = __ldcs(p + 320);
        const float c3 = __ldcs(p + 352);
        const float d0 = __ldcs(p + 384);
        const float d1 = __ldcs(p + 416);
        const float d2 = __ldcs(p + 448);
        const float d3 = __ldcs(p + 480);

        float* t0 = table + static_cast<std::size_t>(i0) * SA_DIM + lane;
        atomicAdd(t0 + 0,  a0); atomicAdd(t0 + 32, a1);
        atomicAdd(t0 + 64, a2); atomicAdd(t0 + 96, a3);
        float* t1 = table + static_cast<std::size_t>(i1) * SA_DIM + lane;
        atomicAdd(t1 + 0,  b0); atomicAdd(t1 + 32, b1);
        atomicAdd(t1 + 64, b2); atomicAdd(t1 + 96, b3);
        float* t2 = table + static_cast<std::size_t>(i2) * SA_DIM + lane;
        atomicAdd(t2 + 0,  c0); atomicAdd(t2 + 32, c1);
        atomicAdd(t2 + 64, c2); atomicAdd(t2 + 96, c3);
        float* t3 = table + static_cast<std::size_t>(i3) * SA_DIM + lane;
        atomicAdd(t3 + 0,  d0); atomicAdd(t3 + 32, d1);
        atomicAdd(t3 + 64, d2); atomicAdd(t3 + 96, d3);
    }

    // tail: up to 3 leftover rows, one warp each
    const long long tail = n & 3;
    if (gw < tail) {
        const long long row = (ng << 2) + gw;
        const int i0 = index[row];
        const float* p = grad + row * SA_DIM + lane;
        const float a0 = __ldcs(p + 0);
        const float a1 = __ldcs(p + 32);
        const float a2 = __ldcs(p + 64);
        const float a3 = __ldcs(p + 96);
        float* t0 = table + static_cast<std::size_t>(i0) * SA_DIM + lane;
        atomicAdd(t0 + 0, a0); atomicAdd(t0 + 32, a1);
        atomicAdd(t0 + 64, a2); atomicAdd(t0 + 96, a3);
    }
}

// ---- launcher ---------------------------------------------------------
inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    const long long n4 = static_cast<long long>(num_rows) * (SA_DIM / 4);
    if (((reinterpret_cast<uintptr_t>(table)) & 15u) == 0) {
        long long zb = (n4 + 255) >> 8;
        if (zb > 142 * 16) zb = 142 * 16;
        if (zb < 1) zb = 1;
        sa_zero_vec_kernel<<<static_cast<unsigned>(zb), 256, 0, stream>>>(
            reinterpret_cast<float4*>(table), n4);
    } else {
        const long long ne = static_cast<long long>(num_rows) * SA_DIM;
        long long zb = (ne + 255) >> 8;
        if (zb > 142 * 16) zb = 142 * 16;
        if (zb < 1) zb = 1;
        sa_zero_scalar_kernel<<<static_cast<unsigned>(zb), 256, 0, stream>>>(table, ne);
    }

    if (n <= 0) return;
    const long long groups = n >> 2;
    const long long gneed = groups > 0 ? groups : 1;
    long long blocks = (gneed + 7) >> 3;
    if (blocks > 142 * 12) blocks = 142 * 12;
    if (blocks < 1) blocks = 1;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(grad, index, table, n);
}
