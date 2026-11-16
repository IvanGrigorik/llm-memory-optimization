// Persistent single-pass decoupled look-back scan: one read and one write of the data.
// Each block owns tiles blockIdx.x + k*gridDim.x (no ticket atomic) and prefetches the next tile's
// input into registers before the look-back and store of the current tile, hiding load latency.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int SCAN_THREADS = 256;
constexpr int SCAN_WARPS = SCAN_THREADS / 32;
constexpr int SCAN_CHUNKS = 4;
constexpr int SCAN_TILE = SCAN_THREADS * 4 * SCAN_CHUNKS;  // 4096 elements per block
constexpr unsigned int FULL_MASK = 0xffffffffu;

// Status word: high 32 bits = flag (0 none, 1 aggregate, 2 inclusive prefix), low 32 bits = value.
__device__ __forceinline__ void status_store(unsigned long long* p, unsigned long long v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long status_load(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ bool tile_full(long long base, long long n, int vec_ok) {
    return vec_ok && (base + SCAN_TILE <= n);
}

// Element (k, t, c) is tile offset k*1024 + 4t + c.
__device__ __forceinline__ void load_tile(const unsigned int* __restrict__ in, long long n,
                                          long long base, int vec_ok, int t,
                                          unsigned int (&e)[SCAN_CHUNKS][4]) {
    if (tile_full(base, n, vec_ok)) {
        const uint4* in4 = reinterpret_cast<const uint4*>(in + base);
#pragma unroll
        for (int k = 0; k < SCAN_CHUNKS; ++k) {
            const uint4 v = in4[k * SCAN_THREADS + t];
            e[k][0] = v.x; e[k][1] = v.y; e[k][2] = v.z; e[k][3] = v.w;
        }
    } else {
#pragma unroll
        for (int k = 0; k < SCAN_CHUNKS; ++k)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const long long idx = base + k * (SCAN_THREADS * 4) + t * 4 + c;
                e[k][c] = idx < n ? in[idx] : 0u;
            }
    }
}

__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status,
            long long n, int vec_ok, long long num_tiles) {
    __shared__ unsigned int s_warp[SCAN_WARPS][SCAN_CHUNKS];
    __shared__ unsigned int s_excl;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const long long stride = gridDim.x;
    long long tile = blockIdx.x;

    unsigned int e[SCAN_CHUNKS][4];
    load_tile(in, n, tile * SCAN_TILE, vec_ok, t, e);

    while (true) {
        const long long nxt = tile + stride;
        const bool has_next = nxt < num_tiles;
        // Prefetch the next tile while this tile is processed.
        unsigned int en[SCAN_CHUNKS][4];
        if (has_next) load_tile(in, n, nxt * SCAN_TILE, vec_ok, t, en);

        const long long base = tile * SCAN_TILE;
        const bool vec = tile_full(base, n, vec_ok);

        unsigned int pre[SCAN_CHUNKS][4], s[SCAN_CHUNKS], incl[SCAN_CHUNKS];
#pragma unroll
        for (int k = 0; k < SCAN_CHUNKS; ++k) {
            pre[k][0] = e[k][0];
            pre[k][1] = pre[k][0] + e[k][1];
            pre[k][2] = pre[k][1] + e[k][2];
            pre[k][3] = pre[k][2] + e[k][3];
            s[k] = pre[k][3];
            unsigned int x = s[k];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned int y = __shfl_up_sync(FULL_MASK, x, off);
                if (lane >= off) x += y;
            }
            incl[k] = x;
            if (lane == 31) s_warp[warp][k] = x;
        }
        __syncthreads();

        unsigned int tot[SCAN_CHUNKS] = {0u, 0u, 0u, 0u}, wp[SCAN_CHUNKS] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int w = 0; w < SCAN_WARPS; ++w)
#pragma unroll
            for (int k = 0; k < SCAN_CHUNKS; ++k) {
                const unsigned int v = s_warp[w][k];
                tot[k] += v;
                if (w < warp) wp[k] += v;
            }
        unsigned int cb[SCAN_CHUNKS + 1];
        cb[0] = 0u;
#pragma unroll
        for (int k = 0; k < SCAN_CHUNKS; ++k) cb[k + 1] = cb[k] + tot[k];
        const unsigned int Ttot = cb[SCAN_CHUNKS];

        // Decoupled look-back, performed by warp 0.
        if (warp == 0) {
            if (tile == 0) {
                if (lane == 0) {
                    status_store(&status[0], (2ull << 32) | Ttot);
                    s_excl = 0u;
                }
            } else {
                if (lane == 0) status_store(&status[tile], (1ull << 32) | Ttot);
                unsigned int excl = 0u;
                long long j = tile - 1;
                while (true) {
                    const long long q = j - lane;
                    unsigned int flag = 2u, val = 0u;
                    if (q >= 0) {
                        unsigned long long w;
                        do { w = status_load(&status[q]); } while (static_cast<unsigned int>(w >> 32) == 0u);
                        flag = static_cast<unsigned int>(w >> 32);
                        val = static_cast<unsigned int>(w);
                    }
                    const unsigned int m2 = __ballot_sync(FULL_MASK, flag == 2u);
                    if (m2) {
                        const int p = __ffs(m2) - 1;
                        excl += __reduce_add_sync(FULL_MASK, lane <= p ? val : 0u);
                        break;
                    }
                    excl += __reduce_add_sync(FULL_MASK, val);
                    j -= 32;
                }
                if (lane == 0) {
                    status_store(&status[tile], (2ull << 32) | (excl + Ttot));
                    s_excl = excl;
                }
            }
        }
        __syncthreads();
        const unsigned int carry = s_excl;

        // Output: carry + chunk base + warp prefix + thread prefix + in-vector prefix.
        if (vec) {
            uint4* out4 = reinterpret_cast<uint4*>(out + base);
#pragma unroll
            for (int k = 0; k < SCAN_CHUNKS; ++k) {
                const unsigned int o = carry + cb[k] + wp[k] + (incl[k] - s[k]);
                uint4 v;
                v.x = o + pre[k][0];
                v.y = o + pre[k][1];
                v.z = o + pre[k][2];
                v.w = o + pre[k][3];
                out4[k * SCAN_THREADS + t] = v;
            }
        } else {
#pragma unroll
            for (int k = 0; k < SCAN_CHUNKS; ++k) {
                const unsigned int o = carry + cb[k] + wp[k] + (incl[k] - s[k]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const long long idx = base + k * (SCAN_THREADS * 4) + t * 4 + c;
                    if (idx < n) out[idx] = o + pre[k][c];
                }
            }
        }

        if (!has_next) break;
#pragma unroll
        for (int k = 0; k < SCAN_CHUNKS; ++k)
#pragma unroll
            for (int c = 0; c < 4; ++c) e[k][c] = en[k][c];
        tile = nxt;
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t bytes = static_cast<size_t>(tiles) * sizeof(unsigned long long);

    // Persistent grid: one resident wave of blocks, so every look-back predecessor is resident.
    int dev = 0, sms = 1, bps = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, scan_kernel, SCAN_THREADS, 0);
    if (bps < 1) bps = 1;
    const long long cap = static_cast<long long>(sms) * bps;
    const long long grid = tiles < cap ? tiles : cap;

    unsigned char* ws = nullptr;
    cudaMallocAsync(&ws, bytes, stream);
    cudaMemsetAsync(ws, 0, bytes, stream);  // zeroes all status flags
    unsigned long long* status = reinterpret_cast<unsigned long long*>(ws);
    const int vec_ok = ((((uintptr_t)in) | ((uintptr_t)out)) & 15u) == 0 ? 1 : 0;
    scan_kernel<<<static_cast<unsigned int>(grid), SCAN_THREADS, 0, stream>>>(in, out, status, n, vec_ok, tiles);
    cudaFreeAsync(ws, stream);
}
