// Single-pass decoupled look-back inclusive scan (uint32, wrap-around).
// Tile = 512 threads x 4 uint4 = 8192 elements; more loads in flight per thread.
// Status word per tile: high 32 bits flag (1=aggregate, 2=inclusive prefix), low 32 bits value.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int SCAN_THREADS = 512;
constexpr int SCAN_V = 4;                               // uint4 vectors per thread
constexpr int SCAN_TILE = SCAN_THREADS * 4 * SCAN_V;    // 8192 elements per tile
constexpr int SCAN_VSTRIDE = SCAN_THREADS * 4;          // element offset between vectors of a tile
constexpr unsigned FLAG_AGG = 1u, FLAG_PREFIX = 2u;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ unsigned long long ld_status(const unsigned long long* p) {
    return *reinterpret_cast<const volatile unsigned long long*>(p);
}
__device__ __forceinline__ void st_status(unsigned long long* p, unsigned long long v) {
    *reinterpret_cast<volatile unsigned long long*>(p) = v;
}

__device__ __forceinline__ void load4(const unsigned* in, long long idx, long long n, bool aligned, unsigned* v) {
    if (idx + 4 <= n) {
        if (aligned) {
            uint4 q = *reinterpret_cast<const uint4*>(in + idx);
            v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = in[idx + k];
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = (idx + k < n) ? in[idx + k] : 0u;
    }
}

__device__ __forceinline__ void store4(unsigned* out, long long idx, long long n, bool aligned, const unsigned* v) {
    if (idx + 4 <= n) {
        if (aligned) {
            *reinterpret_cast<uint4*>(out + idx) = make_uint4(v[0], v[1], v[2], v[3]);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) out[idx + k] = v[k];
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (idx + k < n) out[idx + k] = v[k];
    }
}

// Warp-wide look-back over predecessor tiles; returns exclusive prefix of this tile (same in all lanes).
__device__ __forceinline__ unsigned lookback(const unsigned long long* status, unsigned tile, int lane) {
    unsigned excl = 0;
    for (int win = (int)tile - 1; win >= 0; win -= 32) {
        const int k = win - lane;
        const bool valid = k >= 0;
        unsigned flag = 0, val = 0;
        if (valid) {
            unsigned long long st;
            do { st = ld_status(&status[k]); } while ((st >> 32) == 0);
            flag = (unsigned)(st >> 32);
            val = (unsigned)st;
        }
        const unsigned pm = __ballot_sync(FULL, valid && flag == FLAG_PREFIX);
        const int p = pm ? (__ffs(pm) - 1) : 32;
        const bool inc = valid && (lane <= p);
        const unsigned c = inc ? val : 0u;
        excl += __reduce_add_sync(FULL, c);
        if (pm) break;
    }
    return excl;
}

__global__ void __launch_bounds__(SCAN_THREADS, 2)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned int* __restrict__ counter, unsigned long long* __restrict__ status,
            long long n, bool aligned) {
    __shared__ unsigned int s_tile;
    __shared__ unsigned int warp_tot[SCAN_V][16];
    __shared__ unsigned int wscan[SCAN_V][16];
    __shared__ unsigned int s_excl;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) s_tile = atomicAdd(counter, 1u);
    __syncthreads();
    const unsigned tile = s_tile;
    const long long base = (long long)tile * SCAN_TILE;

    long long idx[SCAN_V];
    unsigned v[SCAN_V][4];
#pragma unroll
    for (int j = 0; j < SCAN_V; ++j) {
        idx[j] = base + (long long)j * SCAN_VSTRIDE + 4LL * t;
        load4(in, idx[j], n, aligned, v[j]);
    }

    // in-thread inclusive prefixes per vector
    unsigned p[SCAN_V][4];
    unsigned s[SCAN_V], w[SCAN_V];
#pragma unroll
    for (int j = 0; j < SCAN_V; ++j) {
        p[j][0] = v[j][0];
#pragma unroll
        for (int k = 1; k < 4; ++k) p[j][k] = p[j][k - 1] + v[j][k];
        s[j] = p[j][3];
        w[j] = s[j];
    }

    // warp inclusive scans per channel
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
#pragma unroll
        for (int j = 0; j < SCAN_V; ++j) {
            const unsigned y = __shfl_up_sync(FULL, w[j], off);
            if (lane >= off) w[j] += y;
        }
    }
    if (lane == 31) {
#pragma unroll
        for (int j = 0; j < SCAN_V; ++j) warp_tot[j][warp] = w[j];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < SCAN_V; ++j) {
            unsigned a = lane < 16 ? warp_tot[j][lane] : 0u;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned y = __shfl_up_sync(FULL, a, off);
                if (lane >= off) a += y;
            }
            if (lane < 16) wscan[j][lane] = a;
        }
    }
    __syncthreads();

    unsigned tot[SCAN_V], chan_base[SCAN_V], ex[SCAN_V];
    unsigned agg = 0;
#pragma unroll
    for (int j = 0; j < SCAN_V; ++j) {
        tot[j] = wscan[j][15];
        ex[j] = (w[j] - s[j]) + (warp ? wscan[j][warp - 1] : 0u);
        chan_base[j] = agg;
        agg += tot[j];
    }

    // publish aggregate, look back (warp 0), publish inclusive prefix
    if (t == 0 && tile > 0)
        st_status(&status[tile], ((unsigned long long)FLAG_AGG << 32) | agg);
    if (warp == 0) {
        const unsigned excl = lookback(status, tile, lane);
        if (lane == 0) {
            st_status(&status[tile], ((unsigned long long)FLAG_PREFIX << 32) | (unsigned long long)(excl + agg));
            s_excl = excl;
        }
    }
    __syncthreads();
    const unsigned excl = s_excl;

#pragma unroll
    for (int j = 0; j < SCAN_V; ++j) {
        const unsigned e = excl + chan_base[j] + ex[j];
        unsigned o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) o[k] = e + p[j][k];
        store4(out, idx[j], n, aligned, o);
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t bytes = 256 + static_cast<size_t>(tiles) * 8;
    unsigned char* buf = nullptr;
    cudaMallocAsync(&buf, bytes, stream);
    cudaMemsetAsync(buf, 0, bytes, stream);
    unsigned int* counter = reinterpret_cast<unsigned int*>(buf);
    unsigned long long* status = reinterpret_cast<unsigned long long*>(buf + 256);
    const bool aligned = ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
    scan_kernel<<<static_cast<unsigned>(tiles), SCAN_THREADS, 0, stream>>>(in, out, counter, status, n, aligned);
    cudaFreeAsync(buf, stream);
}
