// Single-pass decoupled look-back inclusive scan (uint32, wrap-around).
// Tile = 512 threads x 2 uint4 = 4096 elements. Dynamic tile ids via atomic counter.
// Status word per tile: high 32 bits flag (1=aggregate, 2=inclusive prefix), low 32 bits value.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

constexpr int SCAN_THREADS = 512;
constexpr int SCAN_TILE = SCAN_THREADS * 8;  // 4096 elements per tile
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

__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned int* __restrict__ counter, unsigned long long* __restrict__ status,
            long long n, bool aligned) {
    __shared__ unsigned int s_tile;
    __shared__ unsigned int warp_tot0[16], warp_tot1[16];
    __shared__ unsigned int wscan0[16], wscan1[16];
    __shared__ unsigned int s_excl;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) s_tile = atomicAdd(counter, 1u);
    __syncthreads();
    const unsigned tile = s_tile;
    const long long base = (long long)tile * SCAN_TILE;
    const long long i0 = base + 4LL * t;          // vector 0
    const long long i1 = base + 2048LL + 4LL * t; // vector 1

    unsigned v0[4], v1[4];
    load4(in, i0, n, aligned, v0);
    load4(in, i1, n, aligned, v1);

    // in-thread inclusive prefixes
    unsigned p0[4], p1[4];
    p0[0] = v0[0]; p1[0] = v1[0];
#pragma unroll
    for (int k = 1; k < 4; ++k) { p0[k] = p0[k - 1] + v0[k]; p1[k] = p1[k - 1] + v1[k]; }
    const unsigned s0 = p0[3], s1 = p1[3];

    // warp inclusive scans
    unsigned w0 = s0, w1 = s1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned y0 = __shfl_up_sync(FULL, w0, off);
        const unsigned y1 = __shfl_up_sync(FULL, w1, off);
        if (lane >= off) { w0 += y0; w1 += y1; }
    }
    if (lane == 31) { warp_tot0[warp] = w0; warp_tot1[warp] = w1; }
    __syncthreads();
    if (warp == 0) {
        unsigned a0 = lane < 16 ? warp_tot0[lane] : 0u;
        unsigned a1 = lane < 16 ? warp_tot1[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned y0 = __shfl_up_sync(FULL, a0, off);
            const unsigned y1 = __shfl_up_sync(FULL, a1, off);
            if (lane >= off) { a0 += y0; a1 += y1; }
        }
        if (lane < 16) { wscan0[lane] = a0; wscan1[lane] = a1; }
    }
    __syncthreads();

    const unsigned ex0 = (w0 - s0) + (warp ? wscan0[warp - 1] : 0u);
    const unsigned ex1 = (w1 - s1) + (warp ? wscan1[warp - 1] : 0u);
    const unsigned tot0 = wscan0[15];
    const unsigned agg = tot0 + wscan1[15];

    // publish aggregate, then look back (warp 0) and publish inclusive prefix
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

    const unsigned e0 = excl + ex0;
    const unsigned e1 = excl + tot0 + ex1;
    unsigned o0[4], o1[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { o0[k] = e0 + p0[k]; o1[k] = e1 + p1[k]; }
    store4(out, i0, n, aligned, o0);
    store4(out, i1, n, aligned, o1);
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
