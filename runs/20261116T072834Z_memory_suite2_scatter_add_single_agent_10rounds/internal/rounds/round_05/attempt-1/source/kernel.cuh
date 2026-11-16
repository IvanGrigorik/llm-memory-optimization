// Round 5: cut table traffic. A cheap counting pass classifies every table row:
//   count==1 -> the single contributor does a plain store (no zero, no read-modify-write)
//   count!=1 -> the row is zeroed first and accumulated with atomics, as before
// That removes ~260K rows x (512 B zero + 512 B RMW read) of DRAM traffic for the
// canonical case. The main kernel reads one byte flag per row from an L2-resident array.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;
constexpr int SA_SLOTS = 32;     // cached table rows in shared memory
constexpr int SA_GRID = 142 * 20;
constexpr int SA_SUB = 4;        // sub-counters per row (kills hot-row atomic contention)

// ---- pass 1: count contributions per table row -------------------------
__global__ void sa_count_kernel(const int* __restrict__ index, int* __restrict__ cnt, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long s = static_cast<long long>(gridDim.x) * blockDim.x;
    for (; i < n; i += s) {
        const int idx = __ldg(index + i);
        atomicAdd(cnt + static_cast<std::size_t>(idx) * SA_SUB + static_cast<int>(i & (SA_SUB - 1)), 1);
    }
}

// ---- pass 2: flag count==1 rows, zero the rest -------------------------
__global__ __launch_bounds__(256) void sa_flag_zero_vec_kernel(float* __restrict__ table,
                                                               const int* __restrict__ cnt,
                                                               unsigned char* __restrict__ flag,
                                                               long long num_rows) {
    const int lane = threadIdx.x & 31;
    const int nwarp = blockDim.x >> 5;
    long long r = static_cast<long long>(blockIdx.x) * nwarp + (threadIdx.x >> 5);
    const long long s = static_cast<long long>(gridDim.x) * nwarp;
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (; r < num_rows; r += s) {
        int tot = 0;
        if (lane == 0) {
            const int4 c = *reinterpret_cast<const int4*>(cnt + r * SA_SUB);
            tot = c.x + c.y + c.z + c.w;
            flag[r] = (tot == 1) ? static_cast<unsigned char>(1) : static_cast<unsigned char>(0);
        }
        tot = __shfl_sync(0xffffffffu, tot, 0);
        if (tot != 1) {
            reinterpret_cast<float4*>(table + r * SA_DIM)[lane] = z;
        }
    }
}

__global__ __launch_bounds__(256) void sa_flag_zero_scalar_kernel(float* __restrict__ table,
                                                                  const int* __restrict__ cnt,
                                                                  unsigned char* __restrict__ flag,
                                                                  long long num_rows) {
    const int lane = threadIdx.x & 31;
    const int nwarp = blockDim.x >> 5;
    long long r = static_cast<long long>(blockIdx.x) * nwarp + (threadIdx.x >> 5);
    const long long s = static_cast<long long>(gridDim.x) * nwarp;
    for (; r < num_rows; r += s) {
        int tot = 0;
        if (lane == 0) {
            const int4 c = *reinterpret_cast<const int4*>(cnt + r * SA_SUB);
            tot = c.x + c.y + c.z + c.w;
            flag[r] = (tot == 1) ? static_cast<unsigned char>(1) : static_cast<unsigned char>(0);
        }
        tot = __shfl_sync(0xffffffffu, tot, 0);
        if (tot != 1) {
            float* p = table + r * SA_DIM + lane;
            p[0] = 0.f; p[32] = 0.f; p[64] = 0.f; p[96] = 0.f;
        }
    }
}

// ---- accumulate one grad row ------------------------------------------
#define SA_ACC(IDX, V0, V1, V2, V3)                                              \
    do {                                                                         \
        const int _idx = (IDX);                                                  \
        if (flag[_idx]) {                                                        \
            float* _g = table + static_cast<std::size_t>(_idx) * SA_DIM + lane;   \
            _g[0] = (V0); _g[32] = (V1); _g[64] = (V2); _g[96] = (V3);            \
        } else {                                                                 \
            const int _slot = static_cast<int>((static_cast<unsigned>(_idx) * 2654435761u) >> 27); \
            bool _hit = (tag[_slot] == _idx);                                    \
            if (!_hit) {                                                         \
                if (seen[_slot] == _idx) {                                       \
                    int _o = -2;                                                 \
                    if (lane == 0) _o = atomicCAS(&tag[_slot], -1, _idx);         \
                    _o = __shfl_sync(0xffffffffu, _o, 0);                        \
                    _hit = (_o == -1) || (_o == _idx);                           \
                } else if (lane == 0) {                                          \
                    atomicExch(&seen[_slot], _idx);                              \
                }                                                                \
            }                                                                    \
            if (_hit) {                                                          \
                float* _a = acc + _slot * SA_DIM + lane;                          \
                atomicAdd(_a + 0,  (V0));                                        \
                atomicAdd(_a + 32, (V1));                                        \
                atomicAdd(_a + 64, (V2));                                        \
                atomicAdd(_a + 96, (V3));                                        \
            } else {                                                             \
                float* _g = table + static_cast<std::size_t>(_idx) * SA_DIM + lane; \
                atomicAdd(_g + 0,  (V0));                                        \
                atomicAdd(_g + 32, (V1));                                        \
                atomicAdd(_g + 64, (V2));                                        \
                atomicAdd(_g + 96, (V3));                                        \
            }                                                                    \
        }                                                                        \
    } while (0)

// ---- pass 3: main kernel ----------------------------------------------
__global__ __launch_bounds__(256) void scatter_add_kernel(const float* __restrict__ grad,
                                                          const int* __restrict__ index,
                                                          float* __restrict__ table,
                                                          const unsigned char* __restrict__ flag,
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

    const long long step = static_cast<long long>(gridDim.x) * nwarp * 4;
    long long r0 = static_cast<long long>(blockIdx.x) * nwarp * 4 + static_cast<long long>(warp) * 4;

    for (; r0 < n; r0 += step) {
        if (r0 + 3 < n) {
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
            for (long long r = r0; r < n && r < r0 + 4; ++r) {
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
    static int* s_cnt = nullptr;
    static unsigned char* s_flag = nullptr;
    static long long s_rows = 0;
    if (static_cast<long long>(num_rows) > s_rows) {
        if (s_cnt) cudaFree(s_cnt);
        if (s_flag) cudaFree(s_flag);
        const std::size_t nc = static_cast<std::size_t>(num_rows) * SA_SUB;
        cudaMalloc(reinterpret_cast<void**>(&s_cnt), nc * sizeof(int));
        cudaMalloc(reinterpret_cast<void**>(&s_flag), static_cast<std::size_t>(num_rows));
        s_rows = num_rows;
    }
    if (num_rows > 0) {
        cudaMemsetAsync(s_cnt, 0, static_cast<std::size_t>(num_rows) * SA_SUB * sizeof(int), stream);
        if (n > 0) {
            long long cb = (n + 255) >> 8;
            if (cb > 142 * 16) cb = 142 * 16;
            if (cb < 1) cb = 1;
            sa_count_kernel<<<static_cast<unsigned>(cb), 256, 0, stream>>>(index, s_cnt, n);
        }
        const long long warps = (static_cast<long long>(num_rows) + 7) >> 3;
        long long zb = warps > 142 * 32 ? 142 * 32 : warps;
        if (zb < 1) zb = 1;
        if ((reinterpret_cast<uintptr_t>(table) & 15u) == 0) {
            sa_flag_zero_vec_kernel<<<static_cast<unsigned>(zb), 256, 0, stream>>>(table, s_cnt, s_flag, num_rows);
        } else {
            sa_flag_zero_scalar_kernel<<<static_cast<unsigned>(zb), 256, 0, stream>>>(table, s_cnt, s_flag, num_rows);
        }
    }

    if (n <= 0) return;
    long long need = (n + 31) / 32;
    long long blocks = need < SA_GRID ? need : SA_GRID;
    if (blocks < 1) blocks = 1;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(grad, index, table, s_flag, n);
}
