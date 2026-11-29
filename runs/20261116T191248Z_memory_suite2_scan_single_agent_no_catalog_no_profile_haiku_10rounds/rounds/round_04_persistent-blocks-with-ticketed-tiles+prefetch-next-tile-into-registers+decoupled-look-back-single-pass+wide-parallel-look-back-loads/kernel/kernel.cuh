// Persistent single-pass decoupled look-back inclusive scan (uint32, wrapping).
// Blocks take tiles via an atomic ticket counter (two tickets ahead), prefetch the next
// tile's input into registers while the current tile is scanned and look-back resolved,
// and publish per-tile status words (flag<<32 | value) for look-back.
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 256;
constexpr int SCAN_VPT = 4;                              // uint4 vectors per thread
constexpr int SCAN_ITEMS = SCAN_VPT * 4;                 // 16 elements per thread
constexpr int SCAN_TILE = SCAN_THREADS * SCAN_ITEMS;     // 4096 elements per tile
constexpr int SCAN_WARPS = SCAN_THREADS / 32;
constexpr int LB_W = 4;                                  // look-back loads per lane per round

__device__ __forceinline__ unsigned long long status_load(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void status_store(unsigned long long* p, unsigned long long v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned int warp_sum(unsigned int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Loads one tile (natural order, thread t owns uint4 k*THREADS+t) with tail guards.
__device__ __forceinline__ void load_tile(uint4 (&v)[SCAN_VPT], const unsigned int* in, long long n,
                                          long long base, int t) {
#pragma unroll
    for (int k = 0; k < SCAN_VPT; ++k) {
        const long long idx = base + static_cast<long long>(k * SCAN_THREADS + t) * 4;
        if (idx + 4 <= n) {
            v[k] = __ldg(reinterpret_cast<const uint4*>(in + idx));
        } else {
            const unsigned int e0 = idx < n ? in[idx] : 0u;
            const unsigned int e1 = idx + 1 < n ? in[idx + 1] : 0u;
            const unsigned int e2 = idx + 2 < n ? in[idx + 2] : 0u;
            const unsigned int e3 = idx + 3 < n ? in[idx + 3] : 0u;
            v[k] = make_uint4(e0, e1, e2, e3);
        }
    }
}

// Stores one tile from shared memory (natural order) with tail guards.
__device__ __forceinline__ void store_tile(const uint4* s4, unsigned int* out, long long n, long long base, int t) {
#pragma unroll
    for (int k = 0; k < SCAN_VPT; ++k) {
        const long long idx = base + static_cast<long long>(k * SCAN_THREADS + t) * 4;
        const uint4 x = s4[k * SCAN_THREADS + t];
        if (idx + 4 <= n) {
            *reinterpret_cast<uint4*>(out + idx) = x;
        } else {
            if (idx < n) out[idx] = x.x;
            if (idx + 1 < n) out[idx + 1] = x.y;
            if (idx + 2 < n) out[idx + 2] = x.z;
            if (idx + 3 < n) out[idx + 3] = x.w;
        }
    }
}

__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, unsigned int* __restrict__ counter,
            long long n, unsigned int ntiles) {
    __shared__ uint4 s4[SCAN_TILE / 4];
    __shared__ unsigned int warp_sums[SCAN_WARPS];
    __shared__ unsigned int s_cur, s_next, s_excl;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned int full = 0xffffffffu;
    unsigned int* s = reinterpret_cast<unsigned int*>(s4);

    // Prologue: two tickets, current tile and the one after it.
    if (t == 0) {
        s_cur = atomicAdd(counter, 1u);
        s_next = atomicAdd(counter, 1u);
    }
    __syncthreads();
    unsigned int cur = s_cur;

    uint4 v[SCAN_VPT], v2[SCAN_VPT];
#pragma unroll
    for (int k = 0; k < SCAN_VPT; ++k) { v[k] = make_uint4(0u, 0u, 0u, 0u); v2[k] = v[k]; }
    if (cur < ntiles) load_tile(v, in, n, static_cast<long long>(cur) * SCAN_TILE, t);

    while (cur < ntiles) {
        const long long base = static_cast<long long>(cur) * SCAN_TILE;
        const unsigned int nid = s_next;  // ticket for the next tile (set before last sync)
        if (nid < ntiles) load_tile(v2, in, n, static_cast<long long>(nid) * SCAN_TILE, t);

        // Stage current tile's registers into shared memory.
#pragma unroll
        for (int k = 0; k < SCAN_VPT; ++k) s4[k * SCAN_THREADS + t] = v[k];
        unsigned int tk = 0u;
        if (t == 0) tk = atomicAdd(counter, 1u);  // ticket two tiles ahead
        __syncthreads();  // S1

        // Each thread reads its 16 contiguous elements and scans them locally.
        unsigned int r[SCAN_ITEMS];
#pragma unroll
        for (int q = 0; q < SCAN_VPT; ++q) {
            const uint4 x = s4[t * SCAN_VPT + q];
            r[4 * q + 0] = x.x; r[4 * q + 1] = x.y; r[4 * q + 2] = x.z; r[4 * q + 3] = x.w;
        }
#pragma unroll
        for (int j = 1; j < SCAN_ITEMS; ++j) r[j] += r[j - 1];
        const unsigned int sum = r[SCAN_ITEMS - 1];

        // Block scan of thread sums.
        unsigned int x = sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int y = __shfl_up_sync(full, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) warp_sums[warp] = x;
        __syncthreads();  // A

        if (warp == 0) {
            unsigned int w = (lane < SCAN_WARPS) ? warp_sums[lane] : 0u;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned int y = __shfl_up_sync(full, w, o);
                if (lane >= o) w += y;
            }
            if (lane < SCAN_WARPS) warp_sums[lane] = w;
            const unsigned int total = __shfl_sync(full, w, SCAN_WARPS - 1);
            if (lane == 0) {
                const unsigned long long packed =
                    (static_cast<unsigned long long>(cur == 0 ? 2u : 1u) << 32) | total;
                status_store(&status[cur], packed);
            }
        }
        __syncthreads();  // B

        const unsigned int warp_off = warp ? warp_sums[warp - 1] : 0u;
        const unsigned int excl_t = (x - sum) + warp_off;

        // Warp 0 resolves the exclusive tile prefix via wide look-back.
        if (warp == 0) {
            unsigned int excl = 0u;
            if (cur != 0) {
                const unsigned int total = warp_sums[SCAN_WARPS - 1];
                long long hi = static_cast<long long>(cur) - 1;
                bool found = false;
                while (!found) {
                    unsigned long long st[LB_W];
#pragma unroll
                    for (int w = 0; w < LB_W; ++w) {
                        const long long idx = hi - (w * 32 + lane);
                        st[w] = idx >= 0 ? status_load(&status[idx]) : (2ull << 32);
                    }
#pragma unroll
                    for (int w = 0; w < LB_W; ++w) {
                        const long long idx = hi - (w * 32 + lane);
                        if (idx >= 0) {
                            while ((st[w] >> 32) == 0ull) st[w] = status_load(&status[idx]);
                        }
                    }
#pragma unroll
                    for (int w = 0; w < LB_W; ++w) {
                        const unsigned int val = static_cast<unsigned int>(st[w]);
                        const bool isP = (st[w] >> 32) == 2ull;
                        const unsigned int pm = __ballot_sync(full, isP);
                        if (!found) {
                            if (pm) {
                                const int k = __ffs(pm) - 1;
                                const unsigned int c = (lane <= k) ? val : 0u;
                                excl += warp_sum(c);
                                found = true;
                            } else {
                                excl += warp_sum(val);
                            }
                        }
                    }
                    hi -= 32 * LB_W;
                }
                if (lane == 0) {
                    const unsigned long long packed = (2ull << 32) | (excl + total);
                    status_store(&status[cur], packed);
                }
            }
            if (lane == 0) s_excl = excl;
        }
        __syncthreads();  // C

        // Add global prefix; write results back into shared memory.
        const unsigned int prefix = s_excl + excl_t;
#pragma unroll
        for (int j = 0; j < SCAN_ITEMS; ++j) r[j] += prefix;
#pragma unroll
        for (int q = 0; q < SCAN_VPT; ++q)
            s4[t * SCAN_VPT + q] = make_uint4(r[4 * q + 0], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]);
        __syncthreads();  // D

        store_tile(s4, out, n, base, t);

        // Publish the ticket for the tile after next; visible to all after E.
        if (t == 0) s_next = tk;
        __syncthreads();  // E

        cur = nid;
#pragma unroll
        for (int k = 0; k < SCAN_VPT; ++k) v[k] = v2[k];
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t bytes = 8 + static_cast<size_t>(tiles) * sizeof(unsigned long long);
    void* buf = nullptr;
    cudaMallocAsync(&buf, bytes, stream);
    cudaMemsetAsync(buf, 0, bytes, stream);  // zero counter and status flags
    unsigned int* counter = static_cast<unsigned int*>(buf);
    unsigned long long* status = reinterpret_cast<unsigned long long*>(static_cast<char*>(buf) + 8);

    int dev = 0, sms = 1, per_sm = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, scan_kernel, SCAN_THREADS, 0);
    if (per_sm < 1) per_sm = 1;
    long long grid = static_cast<long long>(sms) * per_sm;
    if (grid > tiles) grid = tiles;

    scan_kernel<<<static_cast<unsigned>(grid), SCAN_THREADS, 0, stream>>>(
        in, out, status, counter, n, static_cast<unsigned int>(tiles));
    cudaFreeAsync(buf, stream);
}
