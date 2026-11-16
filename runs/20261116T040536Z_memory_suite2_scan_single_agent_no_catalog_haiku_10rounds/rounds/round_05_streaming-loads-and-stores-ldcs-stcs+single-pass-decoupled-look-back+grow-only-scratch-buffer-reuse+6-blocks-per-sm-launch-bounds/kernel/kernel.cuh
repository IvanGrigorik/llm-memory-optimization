// Single-pass decoupled look-back scan. Each block owns a 4096-element tile
// (256 threads x 4 rows x 4 contiguous elements), reads and writes it once.
// Tile prefixes are published as packed 64-bit (state<<32 | value) words.
// Input is streamed with evict-first loads, output with streaming stores.
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 256;
constexpr int SCAN_ROWS = 4;                              // 1024-element rows per tile
constexpr int SCAN_WARPS = SCAN_THREADS / 32;
constexpr int SCAN_ROW = SCAN_THREADS * 4;                // elements per row
constexpr int SCAN_TILE = SCAN_ROW * SCAN_ROWS;           // 4096 elements per tile
constexpr unsigned long long SCAN_AGG = 1ull << 32;       // tile aggregate available
constexpr unsigned long long SCAN_INC = 2ull << 32;       // tile inclusive prefix available
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ unsigned long long ld_status(const unsigned long long* p) {
    return *reinterpret_cast<const volatile unsigned long long*>(p);
}
__device__ __forceinline__ void st_status(unsigned long long* p, unsigned long long v) {
    *reinterpret_cast<volatile unsigned long long*>(p) = v;
}

// Warp 0 walks back over predecessor tiles 32 at a time; returns exclusive prefix of tiles < tid.
__device__ unsigned lookback(unsigned long long* status, unsigned tid, int lane) {
    unsigned excl = 0;
    long long pos = (long long)tid - 1;
    while (pos >= 0) {
        const long long p = pos - lane;
        const bool valid = p >= 0;
        unsigned long long v = 0ull;
        if (valid) {
            do { v = ld_status(&status[p]); } while ((v >> 32) == 0ull);
        }
        const unsigned st = valid ? (unsigned)(v >> 32) : 2u;   // out of range acts as inclusive zero
        const unsigned val = (unsigned)v;
        const unsigned mask = __ballot_sync(FULL_MASK, st == 2u);
        if (mask) {
            const int l = __ffs(mask) - 1;
            unsigned c = (lane <= l) ? val : 0u;
            for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(FULL_MASK, c, o);
            excl += c;
            break;
        } else {
            unsigned c = val;
            for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(FULL_MASK, c, o);
            excl += c;
            pos -= 32;
        }
    }
    return excl;
}

__global__ void __launch_bounds__(SCAN_THREADS, 6)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* status, unsigned int* counter, long long n) {
    __shared__ unsigned int wsum[SCAN_WARPS][SCAN_ROWS];
    __shared__ unsigned int s_tile, s_prefix;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) s_tile = atomicAdd(counter, 1u);   // dynamic tile ticket (in-order forward progress)
    __syncthreads();
    const unsigned tid = s_tile;
    const long long base = (long long)tid * SCAN_TILE;

    uint4 g[SCAN_ROWS];
    unsigned s[SCAN_ROWS], ws[SCAN_ROWS];
#pragma unroll
    for (int r = 0; r < SCAN_ROWS; ++r) {
        const long long e = base + r * SCAN_ROW + 4 * t;
        if (e + 4 <= n) {
            g[r] = __ldcs(reinterpret_cast<const uint4*>(in + e));
        } else {
            g[r].x = (e < n) ? in[e] : 0u;
            g[r].y = (e + 1 < n) ? in[e + 1] : 0u;
            g[r].z = (e + 2 < n) ? in[e + 2] : 0u;
            g[r].w = (e + 3 < n) ? in[e + 3] : 0u;
        }
        s[r] = g[r].x + g[r].y + g[r].z + g[r].w;
        ws[r] = s[r];
    }

    // warp inclusive scan of each row's group sums
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
#pragma unroll
        for (int r = 0; r < SCAN_ROWS; ++r) {
            const unsigned v = __shfl_up_sync(FULL_MASK, ws[r], o);
            if (lane >= o) ws[r] += v;
        }
    }
    if (lane == 31) {
#pragma unroll
        for (int r = 0; r < SCAN_ROWS; ++r) wsum[warp][r] = ws[r];
    }
    __syncthreads();

    unsigned rowoff[SCAN_ROWS], wp[SCAN_ROWS];
    unsigned running = 0;
#pragma unroll
    for (int r = 0; r < SCAN_ROWS; ++r) {
        unsigned tot = 0, pre = 0;
#pragma unroll
        for (int w = 0; w < SCAN_WARPS; ++w) {
            const unsigned v = wsum[w][r];
            tot += v;
            pre += (w < warp) ? v : 0u;
        }
        wp[r] = pre;
        rowoff[r] = running;
        running += tot;
    }
    const unsigned T = running;   // tile aggregate

    if (t == 0) st_status(&status[tid], SCAN_AGG | (unsigned long long)T);
    if (warp == 0) {
        const unsigned P = lookback(status, tid, lane);
        if (lane == 0) {
            st_status(&status[tid], SCAN_INC | (unsigned long long)(P + T));
            s_prefix = P;
        }
    }
    __syncthreads();
    const unsigned P = s_prefix;

#pragma unroll
    for (int r = 0; r < SCAN_ROWS; ++r) {
        const long long e = base + r * SCAN_ROW + 4 * t;
        unsigned run = P + rowoff[r] + wp[r] + (ws[r] - s[r]);
        if (e + 4 <= n) {
            uint4 o;
            run += g[r].x; o.x = run;
            run += g[r].y; o.y = run;
            run += g[r].z; o.z = run;
            run += g[r].w; o.w = run;
            __stcs(reinterpret_cast<uint4*>(out + e), o);
        } else {
            run += g[r].x; if (e < n) out[e] = run;
            run += g[r].y; if (e + 1 < n) out[e + 1] = run;
            run += g[r].z; if (e + 2 < n) out[e + 2] = run;
            run += g[r].w; if (e + 3 < n) out[e + 3] = run;
        }
    }
}

// Grow-only scratch buffer reused across calls (holds tile status words and the ticket counter).
struct ScanScratch {
    char* ptr = nullptr;
    size_t cap = 0;
};
inline ScanScratch& scan_scratch() {
    static ScanScratch s;
    return s;
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t status_bytes = (size_t)tiles * sizeof(unsigned long long);
    const size_t bytes = status_bytes + 256;   // status words, then the tile ticket counter
    ScanScratch& sc = scan_scratch();
    if (bytes > sc.cap) {
        if (sc.ptr) cudaFree(sc.ptr);
        cudaMalloc(reinterpret_cast<void**>(&sc.ptr), bytes);
        sc.cap = bytes;
    }
    char* buf = sc.ptr;
    cudaMemsetAsync(buf, 0, bytes, stream);
    scan_kernel<<<static_cast<unsigned>(tiles), SCAN_THREADS, 0, stream>>>(
        in, out, reinterpret_cast<unsigned long long*>(buf),
        reinterpret_cast<unsigned int*>(buf + status_bytes), n);
}
