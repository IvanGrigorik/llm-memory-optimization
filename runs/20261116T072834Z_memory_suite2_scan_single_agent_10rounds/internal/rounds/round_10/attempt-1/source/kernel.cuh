// Single-pass device-wide inclusive scan with decoupled lookback. Only this file is editable.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace scan_impl {

constexpr int TPB  = 256;          // threads per block
constexpr int VPT  = 2;            // uint4 vectors per thread
constexpr int SUB  = TPB * 4;      // 1024 elements per vector round
constexpr int TILE = SUB * VPT;    // 2048 elements per block
constexpr int NW   = TPB / 32;     // 8 warps per block
constexpr int NS   = VPT * NW;     // 16 warp-total entries (tile order)
constexpr int SMEM_INTS = NS + NS + 1;

__device__ __forceinline__ unsigned int warp_scan_inc(unsigned int v, unsigned int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned int t = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= (unsigned int)off) v += t;
    }
    return v;
}

// Single lane: publish this tile's aggregate, then walk back over predecessors until a
// tile with a known inclusive prefix is found (decoupled lookback). Two predecessors are
// read per step so the dependent L2 round trips (and sectors) are halved. The 32-bit tag
// word is unique per launch, so entries left by earlier launches read as "not ready".
__device__ __forceinline__ unsigned int lookback(unsigned long long* partials, int bid,
                                                 unsigned int agg, unsigned int tag) {
    volatile unsigned long long* vp = partials;
    const unsigned int st_agg = tag | 1u, st_pre = tag | 2u;
    const unsigned long long w_agg = (unsigned long long)st_agg << 32;
    const unsigned long long w_pre = (unsigned long long)st_pre << 32;
    if (bid == 0) {
        vp[0] = w_pre | (unsigned long long)agg;
        return 0u;
    }
    vp[bid] = w_agg | (unsigned long long)agg;
    unsigned int run = 0u;
    int i = bid - 1;
    for (;;) {
        if (i < 0) break;                                   // defensive, unreachable
        const int i1 = i - 1;
        const unsigned long long p0 = vp[i];                // both loads issued together
        const unsigned long long p1 = (i1 >= 0) ? vp[i1] : w_pre;
        unsigned int st = (unsigned int)(p0 >> 32);
        if (st == st_pre) { run += (unsigned int)p0; break; }
        if (st != st_agg) { __nanosleep(64); continue; }    // predecessor not published
        run += (unsigned int)p0;
        if (i1 < 0) break;
        st = (unsigned int)(p1 >> 32);
        if (st == st_pre) { run += (unsigned int)p1; break; }
        if (st != st_agg) { i = i1; continue; }             // consumed one tile only
        run += (unsigned int)p1;
        i -= 2;
    }
    vp[bid] = w_pre | (unsigned long long)(run + agg);
    return run;
}

template <bool VEC>
__device__ __forceinline__ void body(const unsigned int* __restrict__ in,
                                     unsigned int* __restrict__ out,
                                     unsigned long long* __restrict__ partials,
                                     long long n, unsigned int tag, unsigned int* smem) {
    unsigned int* s_wt = smem;          // NS warp totals, tile order
    unsigned int* s_off = smem + NS;    // NS exclusive prefixes, tile order
    unsigned int* s_bp = smem + 2 * NS; // block prefix

    const unsigned int t    = threadIdx.x;
    const unsigned int lane = t & 31u;
    const unsigned int w    = t >> 5;
    const int bid = (int)blockIdx.x;
    const long long base = (long long)bid * TILE;

    // coalesced 16 B loads: each warp reads 512 contiguous bytes per vector round
    uint4 x[VPT];
    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const long long i = base + (long long)v * SUB + (long long)t * 4;
        if (VEC && i + 3 < n) {
            x[v] = *reinterpret_cast<const uint4*>(in + i);
        } else {
            uint4 r;
            r.x = (i + 0 < n) ? in[i + 0] : 0u;
            r.y = (i + 1 < n) ? in[i + 1] : 0u;
            r.z = (i + 2 < n) ? in[i + 2] : 0u;
            r.w = (i + 3 < n) ? in[i + 3] : 0u;
            x[v] = r;
        }
    }

    // warp scan, then fold the intra-warp exclusive prefix straight into the registers
    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const unsigned int s  = x[v].x + x[v].y + x[v].z + x[v].w;
        const unsigned int ws = warp_scan_inc(s, lane);
        const unsigned int e  = ws - s;              // exclusive prefix inside the warp
        if (lane == 31) s_wt[v * NW + w] = ws;       // warp total
        unsigned int p = x[v].x + e;
        x[v].x = p;
        p += x[v].y; x[v].y = p;
        p += x[v].z; x[v].z = p;
        p += x[v].w; x[v].w = p;
    }
    __syncthreads();

    if (t == 0) {                                // one lane: serial scan of the warp totals
        unsigned int run = 0u;
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            const unsigned int v = s_wt[i];
            s_off[i] = run;
            run += v;
        }
        s_bp[0] = lookback(partials, bid, run, tag);
    }
    __syncthreads();

    const unsigned int bp = s_bp[0];
    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const unsigned int b = bp + s_off[v * NW + w];
        uint4 o;
        o.x = b + x[v].x;
        o.y = b + x[v].y;
        o.z = b + x[v].z;
        o.w = b + x[v].w;
        const long long i = base + (long long)v * SUB + (long long)t * 4;
        if (VEC && i + 3 < n) {
            *reinterpret_cast<uint4*>(out + i) = o;
        } else {
            if (i + 0 < n) out[i + 0] = o.x;
            if (i + 1 < n) out[i + 1] = o.y;
            if (i + 2 < n) out[i + 2] = o.z;
            if (i + 3 < n) out[i + 3] = o.w;
        }
    }
}

}  // namespace scan_impl

__global__ void scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
                            unsigned long long* __restrict__ partials, long long n, unsigned int tag) {
    extern __shared__ unsigned int smem[];
    scan_impl::body<true>(in, out, partials, n, tag, smem);
}

// Fallback for 16 B-misaligned buffers (not used for cudaMalloc'd data).
__global__ void scan_kernel_scalar(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
                                   unsigned long long* __restrict__ partials, long long n, unsigned int tag) {
    extern __shared__ unsigned int smem[];
    scan_impl::body<false>(in, out, partials, n, tag, smem);
}

// Scratch lives on the host side (no __device__ global, so no module-setup cost) and is
// grown only when a bigger n shows up; the per-launch tag keeps stale entries invalid.
inline unsigned long long* scan_scratch(long long tiles) {
    static unsigned long long* s_buf = nullptr;
    static long long s_cap = 0;
    if (tiles > s_cap) {
        if (s_buf) { cudaFree(s_buf); s_buf = nullptr; s_cap = 0; }
        const long long want = tiles + 4096;
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t)want * sizeof(unsigned long long)) != cudaSuccess) return nullptr;
        cudaMemset(p, 0, (size_t)want * sizeof(unsigned long long));
        s_buf = reinterpret_cast<unsigned long long*>(p);
        s_cap = want;
    }
    return s_buf;
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + scan_impl::TILE - 1) / scan_impl::TILE;
    unsigned long long* partials = scan_scratch(tiles);
    if (!partials) return;
    static unsigned int s_epoch = 0u;
    s_epoch = (s_epoch + 1u) & 0x3FFFFFFFu;
    if (s_epoch == 0u) s_epoch = 1u;
    const unsigned int tag = s_epoch << 2;
    const size_t smem = scan_impl::SMEM_INTS * sizeof(unsigned int);
    const bool aligned = (((uintptr_t)in | (uintptr_t)out) & 15u) == 0u;
    if (aligned)
        scan_kernel<<<(unsigned int)tiles, scan_impl::TPB, smem, stream>>>(in, out, partials, n, tag);
    else
        scan_kernel_scalar<<<(unsigned int)tiles, scan_impl::TPB, smem, stream>>>(in, out, partials, n, tag);
}
