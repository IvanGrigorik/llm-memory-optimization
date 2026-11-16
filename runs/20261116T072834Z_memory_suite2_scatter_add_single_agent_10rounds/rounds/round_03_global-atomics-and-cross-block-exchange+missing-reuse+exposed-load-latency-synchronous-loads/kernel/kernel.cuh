// Round 3 (fixed): round-2 kernel plus
//  (a) a two-hit promotion policy for the shared row cache: a slot is only claimed
//      once the SAME index hashes to it twice, so cold rows no longer steal the
//      slots from the hot rows -> higher capture, fewer global atomics,
//  (b) 2048-row chunks (fewer per-block flush/zero overheads),
//  (c) a wider-parallelism zero kernel.
// All shared-memory accesses that can overlap between warps are atomic (racecheck clean).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;
constexpr int SA_SLOTS = 32;     // cached table rows in shared memory
constexpr int SA_CHUNK = 2048;   // grad rows handled per block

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

// ---- accumulate one grad row ------------------------------------------
#define SA_ACC(IDX, V0, V1, V2, V3)                                              \
    do {                                                                         \
        const int _idx = (IDX);                                                  \
        const int _slot = static_cast<int>((static_cast<unsigned>(_idx) * 2654435761u) >> 27); \
        bool _hit = (tag[_slot] == _idx);                                        \
        if (!_hit) {                                                             \
            if (seen[_slot] == _idx) {                                           \
                int _o = -2;                                                     \
                if (lane == 0) _o = atomicCAS(&tag[_slot], -1, _idx);             \
                _o = __shfl_sync(0xffffffffu, _o, 0);                            \
                _hit = (_o == -1) || (_o == _idx);                               \
            } else if (lane == 0) {                                              \
                atomicExch(&seen[_slot], _idx);                                  \
            }                                                                    \
        }                                                                        \
        if (_hit) {                                                              \
            float* _a = acc + _slot * SA_DIM + lane;                              \
            atomicAdd(_a + 0,  (V0));                                            \
            atomicAdd(_a + 32, (V1));                                            \
            atomicAdd(_a + 64, (V2));                                            \
            atomicAdd(_a + 96, (V3));                                            \
        } else {                                                                 \
            float* _g = table + static_cast<std::size_t>(_idx) * SA_DIM + lane;   \
            atomicAdd(_g + 0,  (V0));                                            \
            atomicAdd(_g + 32, (V1));                                            \
            atomicAdd(_g + 64, (V2));                                            \
            atomicAdd(_g + 96, (V3));                                            \
        }                                                                        \
    } while (0)

// ---- main kernel ------------------------------------------------------
__global__ __launch_bounds__(256) void scatter_add_kernel(const float* __restrict__ grad,
                                                          const int* __restrict__ index,
                                                          float* __restrict__ table,
                                                          long long n) {
    __shared__ int tag[SA_SLOTS];
    __shared__ int seen[SA_SLOTS];
    __shared__ float acc[SA_SLOTS * SA_DIM];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = blockDim.x >> 5;

    for (int i = tid; i < SA_SLOTS * SA_DIM; i += blockDim.x) acc[i] = 0.f;
    if (tid < SA_SLOTS) { tag[tid] = -1; seen[tid] = -1; }
    __syncthreads();

    const long long cbase = static_cast<long long>(blockIdx.x) * SA_CHUNK;
    const long long cend = cbase + SA_CHUNK < n ? cbase + SA_CHUNK : n;
    const long long step = static_cast<long long>(nwarp) * 4;

    for (long long r0 = cbase + static_cast<long long>(warp) * 4; r0 < cend; r0 += step) {
        if (r0 + 3 < cend) {
            const int i0 = index[r0 + 0];
            const int i1 = index[r0 + 1];
            const int i2 = index[r0 + 2];
            const int i3 = index[r0 + 3];
            const float* p = grad + r0 * SA_DIM + lane;
            const float a0 = __ldcs(p + 0),   a1 = __ldcs(p + 32);
            const float a2 = __ldcs(p + 64),  a3 = __ldcs(p + 96);
            const float b0 = __ldcs(p + 128), b1 = __ldcs(p + 160);
            const float b2 = __ldcs(p + 192), b3 = __ldcs(p + 224);
            const float c0 = __ldcs(p + 256), c1 = __ldcs(p + 288);
            const float c2 = __ldcs(p + 320), c3 = __ldcs(p + 352);
            const float d0 = __ldcs(p + 384), d1 = __ldcs(p + 416);
            const float d2 = __ldcs(p + 448), d3 = __ldcs(p + 480);
            SA_ACC(i0, a0, a1, a2, a3);
            SA_ACC(i1, b0, b1, b2, b3);
            SA_ACC(i2, c0, c1, c2, c3);
            SA_ACC(i3, d0, d1, d2, d3);
        } else {
            for (long long r = r0; r < cend; ++r) {
                const int i0 = index[r];
                const float* p = grad + r * SA_DIM + lane;
                const float a0 = __ldcs(p + 0),  a1 = __ldcs(p + 32);
                const float a2 = __ldcs(p + 64), a3 = __ldcs(p + 96);
                SA_ACC(i0, a0, a1, a2, a3);
            }
        }
    }

    __syncthreads();
    for (int s = warp; s < SA_SLOTS; s += nwarp) {
        const int id = tag[s];
        if (id >= 0) {
            float* g = table + static_cast<std::size_t>(id) * SA_DIM + lane;
            const float* a = acc + s * SA_DIM + lane;
            atomicAdd(g + 0,  a[0]);
            atomicAdd(g + 32, a[32]);
            atomicAdd(g + 64, a[64]);
            atomicAdd(g + 96, a[96]);
        }
    }
}

// ---- launcher ---------------------------------------------------------
inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    const long long n4 = static_cast<long long>(num_rows) * (SA_DIM / 4);
    if ((reinterpret_cast<uintptr_t>(table) & 15u) == 0) {
        long long zb = (n4 + 255) >> 8;
        if (zb > 142 * 32) zb = 142 * 32;
        if (zb < 1) zb = 1;
        sa_zero_vec_kernel<<<static_cast<unsigned>(zb), 256, 0, stream>>>(
            reinterpret_cast<float4*>(table), n4);
    } else {
        const long long ne = static_cast<long long>(num_rows) * SA_DIM;
        long long zb = (ne + 255) >> 8;
        if (zb > 142 * 32) zb = 142 * 32;
        if (zb < 1) zb = 1;
        sa_zero_scalar_kernel<<<static_cast<unsigned>(zb), 256, 0, stream>>>(table, ne);
    }

    if (n <= 0) return;
    const long long blocks = (n + SA_CHUNK - 1) / SA_CHUNK;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(grad, index, table, n);
}
