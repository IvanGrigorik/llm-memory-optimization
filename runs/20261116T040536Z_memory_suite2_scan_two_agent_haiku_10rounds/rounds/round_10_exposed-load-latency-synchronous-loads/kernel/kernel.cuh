// Single-pass decoupled look-back inclusive scan: one read and one write of the data.
// Persistent grid: block b starts with tile b (no atomic); later tiles come from a ticket
// counter. Thread 0 issues the ticket at the top of each iteration, so its latency overlaps
// the loads, scan and look-back, and the result is consumed only after the look-back.
// Each tile is 4096 elements; thread t owns uint4 vectors at tile offsets k*1024 + 4t.
// Status words carry a per-call epoch tag, so no per-call memset of the status array is needed.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int SCAN_THREADS = 256;
constexpr int SCAN_WARPS = SCAN_THREADS / 32;
constexpr int SCAN_CHUNKS = 4;
constexpr int SCAN_TILE = SCAN_THREADS * 4 * SCAN_CHUNKS;  // 4096 elements per block
constexpr unsigned int FULL_MASK = 0xffffffffu;

// Status word: high 32 bits = (epoch << 2) | flag (flag 0 none, 1 aggregate, 2 inclusive prefix),
// low 32 bits = value. Words from earlier epochs are treated as not ready.
__device__ __forceinline__ void status_store(unsigned long long* p, unsigned long long v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long status_load(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, unsigned int* __restrict__ counter,
            long long n, int vec_ok, unsigned int base, unsigned int epoch, unsigned int ntiles) {
    __shared__ unsigned int s_warp[SCAN_WARPS][SCAN_CHUNKS];
    __shared__ unsigned int s_next;
    __shared__ unsigned int s_excl;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned int G = gridDim.x;
    const unsigned int ep = epoch;
    unsigned int tile = blockIdx.x;  // first wave: static tile ids 0..G-1

    while (true) {
        const long long tbase = static_cast<long long>(tile) * SCAN_TILE;
        const bool full = tbase + SCAN_TILE <= n;
        const bool vec = full && vec_ok;

        // Ticket for the next dynamic tile: issued early, consumed after the look-back.
        unsigned int fetched = 0u;
        if (t == 0) fetched = atomicAdd(counter, 1u);

        // Load: element (k, t, c) is tile offset k*1024 + 4t + c. Vector loads are coalesced.
        unsigned int e[SCAN_CHUNKS][4];
        if (vec) {
            const uint4* in4 = reinterpret_cast<const uint4*>(in + tbase);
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
                    const long long idx = tbase + k * (SCAN_THREADS * 4) + t * 4 + c;
                    e[k][c] = idx < n ? in[idx] : 0u;
                }
        }

        // In-vector inclusive prefix, then warp-level inclusive scan of each chunk's thread sums.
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

        // Chunk totals, per-chunk bases, and warp prefixes from the small smem table.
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
                    status_store(&status[0], (static_cast<unsigned long long>((ep << 2) | 2u) << 32) | Ttot);
                    s_excl = 0u;
                }
            } else {
                if (lane == 0)
                    status_store(&status[tile], (static_cast<unsigned long long>((ep << 2) | 1u) << 32) | Ttot);
                unsigned int excl = 0u;
                long long j = static_cast<long long>(tile) - 1;
                while (true) {
                    const long long q = j - lane;
                    unsigned int flag = 2u, val = 0u;
                    if (q >= 0) {
                        unsigned long long w;
                        unsigned int hi;
                        do {
                            w = status_load(&status[q]);
                            hi = static_cast<unsigned int>(w >> 32);
                        } while ((hi >> 2) != ep || (hi & 3u) == 0u);
                        flag = hi & 3u;
                        val = static_cast<unsigned int>(w);
                    }
                    const unsigned int m2 = __ballot_sync(FULL_MASK, flag == 2u);
                    if (m2) {
                        const int p = __ffs(m2) - 1;  // nearest inclusive prefix
                        excl += __reduce_add_sync(FULL_MASK, lane <= p ? val : 0u);
                        break;
                    }
                    excl += __reduce_add_sync(FULL_MASK, val);
                    j -= 32;
                }
                if (lane == 0) {
                    status_store(&status[tile],
                                 (static_cast<unsigned long long>((ep << 2) | 2u) << 32) | (excl + Ttot));
                    s_excl = excl;
                }
            }
        }
        // Every tile fetches exactly one ticket, so tickets 0..ntiles-1 cover the dynamic tiles.
        if (t == 0) s_next = G + (fetched - base);
        __syncthreads();
        const unsigned int carry = s_excl;
        const unsigned int next = s_next;

        // Output: carry + chunk base + warp prefix + thread prefix + in-vector prefix.
        if (vec) {
            uint4* out4 = reinterpret_cast<uint4*>(out + tbase);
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
                    const long long idx = tbase + k * (SCAN_THREADS * 4) + t * 4 + c;
                    if (idx < n) out[idx] = o + pre[k][c];
                }
            }
        }

        if (next >= ntiles) break;
        tile = next;
    }
}

// Persistent workspace: status words + ticket counter. Zeroed only on (re)allocation;
// later calls rely on the epoch tag and the ticket base instead of a per-call memset.
struct ScanWs {
    unsigned char* mem = nullptr;
    size_t cap_tiles = 0;
    unsigned int issued = 0;  // total tickets issued so far (mod 2^32)
    unsigned int epoch = 0;   // per-call epoch, never 0 when used
};
static ScanWs g_scan_ws;

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles_ll = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t tiles = static_cast<size_t>(tiles_ll);

    if (g_scan_ws.mem == nullptr || tiles > g_scan_ws.cap_tiles) {
        if (g_scan_ws.mem) cudaFree(g_scan_ws.mem);
        size_t cap = 65536;
        while (cap < tiles) cap <<= 1;
        g_scan_ws.cap_tiles = cap;
        cudaMalloc(reinterpret_cast<void**>(&g_scan_ws.mem), 256 + cap * sizeof(unsigned long long));
        cudaMemsetAsync(g_scan_ws.mem, 0, 256 + cap * sizeof(unsigned long long), stream);
        g_scan_ws.issued = 0;
        g_scan_ws.epoch = 0;
    }
    // Epoch wrap guard: re-zero everything well before the 30-bit epoch overflows.
    if (g_scan_ws.epoch + 1u >= (1u << 30)) {
        cudaMemsetAsync(g_scan_ws.mem, 0, 256 + g_scan_ws.cap_tiles * sizeof(unsigned long long), stream);
        g_scan_ws.issued = 0;
        g_scan_ws.epoch = 0;
    }
    g_scan_ws.epoch += 1u;
    const unsigned int ep = g_scan_ws.epoch;
    const unsigned int base = g_scan_ws.issued;
    unsigned int* counter = reinterpret_cast<unsigned int*>(g_scan_ws.mem);
    unsigned long long* status = reinterpret_cast<unsigned long long*>(g_scan_ws.mem + 256);
    const int vec_ok = ((((uintptr_t)in) | ((uintptr_t)out)) & 15u) == 0 ? 1 : 0;

    // Persistent grid: co-resident capacity (SMs x occupancy), capped by the tile count.
    static int resident = 0;
    if (resident == 0) {
        int dev = 0, sms = 1, bps = 1;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, scan_kernel, SCAN_THREADS, 0);
        resident = sms * bps > 0 ? sms * bps : 1;
    }
    const unsigned int grid = static_cast<unsigned int>(tiles < static_cast<size_t>(resident) ? tiles : resident);

    scan_kernel<<<grid, SCAN_THREADS, 0, stream>>>(
        in, out, status, counter, n, vec_ok, base, ep, static_cast<unsigned int>(tiles));
    g_scan_ws.issued = base + static_cast<unsigned int>(tiles);
}
