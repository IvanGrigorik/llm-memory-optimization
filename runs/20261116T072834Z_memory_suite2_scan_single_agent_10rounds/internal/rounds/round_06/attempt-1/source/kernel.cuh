// Single-pass device-wide inclusive scan with decoupled lookback. Only this file is editable.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace scan_impl {

constexpr int TPB  = 256;          // threads per block
constexpr int VPT  = 4;            // uint4 vectors per thread
constexpr int SUB  = TPB * 4;      // 1024 elements per vector round
constexpr int TILE = SUB * VPT;    // 4096 elements per block
constexpr int NW   = TPB / 32;     // 8 warps per block
constexpr int NS   = VPT * NW;     // 32 warp-total entries (tile order)
constexpr int SMEM_INTS = NS + NS + 1;

__device__ __forceinline__ unsigned int warp_scan_inc(unsigned int v, unsigned int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned int t = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= (unsigned int)off) v += t;
    }
    return v;
}

// Warp 0, all 32 lanes: publish this tile's aggregate, then read a 32-tile window of
// predecessors per step and resolve in one shot whenever the window already holds a tile
// with a known inclusive prefix. The 32-bit tag word is unique per launch, so entries left
// by earlier launches read as "not ready".
__device__ __forceinline__ unsigned int lookback_warp(unsigned long long* partials, int bid,
                                                      unsigned int agg, unsigned int tag) {
    volatile unsigned long long* vp = partials;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int st_agg = tag | 1u, st_pre = tag | 2u;
    const unsigned long long w_agg = (unsigned long long)st_agg << 32;
    const unsigned long long w_pre = (unsigned long long)st_pre << 32;

    if (bid == 0) {
        if (lane == 0) vp[0] = w_pre | (unsigned long long)agg;
        return 0u;
    }
    if (lane == 0) vp[bid] = w_agg | (unsigned long long)agg;

    unsigned int run = 0u;
    int idx = bid - 1;
    for (;;) {
        const int j  = idx - (int)lane;
        const int jj = (j < 0) ? 0 : j;
        unsigned long long p = vp[jj];
        if (j < 0) p = w_pre;                       // virtual prefix of 0 before tile 0
        const unsigned int st  = (unsigned int)(p >> 32);
        const unsigned int val = (unsigned int)p;

        const unsigned int pmask = __ballot_sync(0xffffffffu, st == st_pre);
        const unsigned int amask = __ballot_sync(0xffffffffu, st == st_agg);

        if (pmask) {                                // nearest known prefix in the window?
            const int pf = __ffs((int)pmask) - 1;
            const unsigned int need = (pf == 0) ? 0u : ((1u << pf) - 1u);
            if ((amask & need) == need) {           // closer tiles are all aggregates
                unsigned int s = (lane <= (unsigned int)pf) ? val : 0u;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                run += __shfl_sync(0xffffffffu, s, 0);
                break;
            }
        }
        const unsigned int notagg = ~amask;         // skip the run of ready aggregates
        const int k = notagg ? (__ffs((int)notagg) - 1) : 32;
        if (k > 0) {
            unsigned int s = (lane < (unsigned int)k) ? val : 0u;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            run += __shfl_sync(0xffffffffu, s, 0);
            idx -= k;
        } else {
            __nanosleep(64);                        // immediate predecessor not published
        }
    }
    if (lane == 0) vp[bid] = w_pre | (unsigned long long)(run + agg);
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

    unsigned int excl[VPT];
    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const unsigned int s  = x[v].x + x[v].y + x[v].z + x[v].w;
        const unsigned int ws = warp_scan_inc(s, lane);
        excl[v] = ws - s;                        // exclusive prefix inside the warp
        if (lane == 31) s_wt[v * NW + w] = ws;   // warp total
    }
    __syncthreads();

    if (t < 32) {                                // warp 0
        unsigned int run = 0u;
        if (t == 0) {                            // serial scan of the 32 warp totals
            #pragma unroll
            for (int i = 0; i < NS; ++i) {
                const unsigned int v = s_wt[i];
                s_off[i] = run;
                run += v;
            }
        }
        run = __shfl_sync(0xffffffffu, run, 0);  // block total to every lane
        const unsigned int bp = lookback_warp(partials, bid, run, tag);
        if (t == 0) s_bp[0] = bp;
    }
    __syncthreads();

    const unsigned int bp = s_bp[0];
    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const unsigned int b = bp + s_off[v * NW + w] + excl[v];
        uint4 o;
        o.x = b + x[v].x;
        o.y = o.x + x[v].y;
        o.z = o.y + x[v].z;
        o.w = o.z + x[v].w;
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
// grown only when a bigger n shows up; the per-launch tag keeps stale entries invalid, so
// nothing is zeroed per call.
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
