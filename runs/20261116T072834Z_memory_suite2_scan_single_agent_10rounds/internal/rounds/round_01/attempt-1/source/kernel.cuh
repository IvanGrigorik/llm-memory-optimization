// Single-pass device-wide inclusive scan with decoupled lookback. Only this file is editable.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace scan_impl {

constexpr int TPB  = 256;          // threads per block
constexpr int VPT  = 4;            // uint4 vectors per thread (sub-tiles per block)
constexpr int SUB  = TPB * 4;      // 1024 elements per vector round
constexpr int TILE = SUB * VPT;    // 4096 elements per block
constexpr int NW   = TPB / 32;     // 8 warps per block
constexpr int NS   = VPT * NW;     // 32 warp-total entries (one warp's worth)
constexpr int SMEM_INTS = 2 * NS + VPT + 1;

constexpr unsigned int FLAG_AGG    = 1u;   // tile aggregate known
constexpr unsigned int FLAG_PREFIX = 2u;   // inclusive prefix of tile known

__device__ __forceinline__ unsigned long long pack_flag(unsigned int f, unsigned int v) {
    return ((unsigned long long)f << 32) | (unsigned long long)v;
}

// .cg keeps the flag/value word out of the (non-coherent) L1 so other SMs see it.
__device__ __forceinline__ unsigned long long ld_cg(const unsigned long long* p) {
    unsigned long long r;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(r) : "l"((unsigned long long)p) : "memory");
    return r;
}
__device__ __forceinline__ void st_cg(unsigned long long* p, unsigned long long v) {
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"((unsigned long long)p), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned int warp_scan(unsigned int v, unsigned int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned int t = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= (unsigned int)off) v += t;
    }
    return v;
}

// sum of v over lanes [0, n), broadcast to every lane
__device__ __forceinline__ unsigned int warp_sum_masked(unsigned int v, unsigned int n, unsigned int lane) {
    unsigned int s = (lane < n) ? v : 0u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    return __shfl_sync(0xffffffffu, s, 0);
}

// Warp 0 only: publish this tile's aggregate, then walk back over predecessors until a
// known prefix is found (decoupled lookback), summing aggregates on the way.
__device__ __forceinline__ unsigned int lookback(unsigned long long* __restrict__ partials,
                                                 int bid, unsigned int agg, unsigned int lane) {
    if (bid == 0) {
        if (lane == 0) st_cg(&partials[0], pack_flag(FLAG_PREFIX, agg));
        return 0u;
    }
    if (lane == 0) st_cg(&partials[bid], pack_flag(FLAG_AGG, agg));

    unsigned int running = 0u;
    int idx = bid - 1;
    for (;;) {
        const int j  = idx - (int)lane;
        const int jj = j < 0 ? 0 : j;
        unsigned long long p = ld_cg(&partials[jj]);
        if (j < 0) p = pack_flag(FLAG_PREFIX, 0u);   // past the start: virtual prefix of 0
        const unsigned int flag = (unsigned int)(p >> 32);
        const unsigned int val  = (unsigned int)p;

        const unsigned int pmask = __ballot_sync(0xffffffffu, flag == FLAG_PREFIX);
        const unsigned int amask = __ballot_sync(0xffffffffu, flag == FLAG_AGG);

        if (pmask) {                                   // nearest known prefix?
            const int pf = __ffs((int)pmask) - 1;
            const unsigned int need = (pf == 0) ? 0u : ((1u << pf) - 1u);
            if ((amask & need) == need) {              // all closer tiles are aggregates
                running += warp_sum_masked(val, (unsigned int)pf + 1u, lane);
                break;
            }
        }
        const unsigned int notagg = ~amask;            // skip the run of ready aggregates
        const int k = notagg ? (__ffs((int)notagg) - 1) : 32;
        if (k > 0) {
            running += warp_sum_masked(val, (unsigned int)k, lane);
            idx -= k;
        } else {
            __nanosleep(32);
        }
    }
    if (lane == 0) st_cg(&partials[bid], pack_flag(FLAG_PREFIX, running + agg));
    return running;
}

template <bool VEC>
__device__ __forceinline__ void body(const unsigned int* __restrict__ in,
                                     unsigned int* __restrict__ out,
                                     unsigned long long* __restrict__ partials,
                                     long long n, unsigned int* smem) {
    unsigned int* s_wt  = smem;
    unsigned int* s_off = smem + NS;
    unsigned int* s_tot = smem + 2 * NS;
    unsigned int* s_bp  = smem + 2 * NS + VPT;

    const unsigned int t    = threadIdx.x;
    const unsigned int lane = t & 31u;
    const unsigned int w    = t >> 5;
    const int bid = (int)blockIdx.x;
    const long long base = (long long)bid * TILE;

    // coalesced 16 B loads: warp reads 512 contiguous bytes per vector round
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
        const unsigned int ws = warp_scan(s, lane);
        excl[v] = ws - s;                       // exclusive prefix inside the warp
        if (lane == 31) s_wt[v * NW + w] = ws;  // warp total
    }
    __syncthreads();

    if (t < NS) {                               // warp 0 scans the 32 warp totals
        const unsigned int val  = s_wt[t];
        const unsigned int incl = warp_scan(val, t);
        s_off[t] = incl - val;
        if ((t & (NW - 1)) == NW - 1) s_tot[t / NW] = incl;   // per sub-tile totals
        const unsigned int agg = __shfl_sync(0xffffffffu, incl, NS - 1);
        const unsigned int bp  = lookback(partials, bid, agg, lane);
        if (t == 0) s_bp[0] = bp;
    }
    __syncthreads();

    const unsigned int bp = s_bp[0];
    unsigned int carry = bp;                    // running base of the current sub-tile
    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const unsigned int b = carry + s_off[v * NW + w] + excl[v];
        carry += s_tot[v];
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
                            unsigned long long* __restrict__ partials, long long n) {
    extern __shared__ unsigned int smem[];
    scan_impl::body<true>(in, out, partials, n, smem);
}

// Fallback for 16 B-misaligned buffers (never used for cudaMalloc'd data).
__global__ void scan_kernel_scalar(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
                                   unsigned long long* __restrict__ partials, long long n) {
    extern __shared__ unsigned int smem[];
    scan_impl::body<false>(in, out, partials, n, smem);
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + scan_impl::TILE - 1) / scan_impl::TILE;
    unsigned long long* partials = nullptr;
    const size_t pbytes = (size_t)tiles * sizeof(unsigned long long);
    cudaMallocAsync(reinterpret_cast<void**>(&partials), pbytes, stream);
    cudaMemsetAsync(partials, 0, pbytes, stream);   // all tiles start NOT_READY
    const size_t smem = scan_impl::SMEM_INTS * sizeof(unsigned int);
    const bool aligned = (((uintptr_t)in | (uintptr_t)out) & 15u) == 0u;
    if (aligned)
        scan_kernel<<<(unsigned int)tiles, scan_impl::TPB, smem, stream>>>(in, out, partials, n);
    else
        scan_kernel_scalar<<<(unsigned int)tiles, scan_impl::TPB, smem, stream>>>(in, out, partials, n);
    cudaFreeAsync(partials, stream);
}
