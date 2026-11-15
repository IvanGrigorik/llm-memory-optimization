// Privatized shared-memory histogram. Only this file is editable.
#pragma once
#include <cuda_runtime.h>

#define HIST_BLOCK 256
#define HIST_MAX_SHARED_BINS 11776   /* 46 KiB of uint counters, under the 48 KiB static limit */
#define HIST_WAVES 4

// Per-warp privatized shared histogram. Changes vs round 3: unroll 4 (four
// independent int4 loads in flight, 1/4 the loop overhead), the startup barrier
// is only taken when warps share a replica, and only live bins are cleared.
__global__ __launch_bounds__(HIST_BLOCK)
void histogram_kernel(const int* __restrict__ data,
                      unsigned int* __restrict__ hist,
                      long long n,
                      int bin_base,
                      int bin_count,
                      int span,
                      int replicas) {
    extern __shared__ unsigned int sh[];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    unsigned int* my = sh + (size_t)(warp % replicas) * (size_t)(span + 1);
    const unsigned int span_u = (unsigned int)span;

    // clear this warp's copy: live bins + one scratch slot
    for (int b = lane; b <= bin_count; b += 32) my[b] = 0u;
    if (replicas < (HIST_BLOCK / 32)) __syncthreads();   // only needed when replicas are shared

    const long long stride = (long long)gridDim.x * HIST_BLOCK;
    const long long idx0 = (long long)blockIdx.x * HIST_BLOCK + tid;

    if ((reinterpret_cast<unsigned long long>(data) & 15ULL) == 0ULL) {
        const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
        const long long n4 = n >> 2;
        long long i = idx0;
        for (; i + 3 * stride < n4; i += 4 * stride) {
            const int4 a = __ldcs(&d4[i]);
            const int4 b = __ldcs(&d4[i + stride]);
            const int4 c = __ldcs(&d4[i + 2 * stride]);
            const int4 e = __ldcs(&d4[i + 3 * stride]);
            atomicAdd(&my[min((unsigned int)(a.x - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(a.y - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(a.z - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(a.w - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(b.x - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(b.y - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(b.z - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(b.w - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(c.x - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(c.y - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(c.z - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(c.w - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(e.x - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(e.y - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(e.z - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(e.w - bin_base), span_u)], 1u);
        }
        for (; i < n4; i += stride) {
            const int4 a = __ldcs(&d4[i]);
            atomicAdd(&my[min((unsigned int)(a.x - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(a.y - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(a.z - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(a.w - bin_base), span_u)], 1u);
        }
        // tail of at most 3 elements
        for (long long k = (n4 << 2) + idx0; k < n; k += stride) {
            const int v = data[k];
            atomicAdd(&my[min((unsigned int)(v - bin_base), span_u)], 1u);
        }
    } else {
        for (long long k = idx0; k < n; k += stride) {
            const int v = data[k];
            atomicAdd(&my[min((unsigned int)(v - bin_base), span_u)], 1u);
        }
    }

    __syncthreads();
    for (int b = tid; b < bin_count; b += HIST_BLOCK) {
        unsigned int sum = 0u;
        for (int r = 0; r < replicas; ++r) sum += sh[(size_t)r * (size_t)(span + 1) + b];
        if (sum) atomicAdd(&hist[bin_base + b], sum);
    }
}

inline void launch_histogram(const int* data, unsigned int* hist, long long n, int num_bins, cudaStream_t stream) {
    if (num_bins <= 0) return;
    cudaMemsetAsync(hist, 0, static_cast<size_t>(num_bins) * sizeof(unsigned int), stream);
    if (n <= 0) return;

    const int warps = HIST_BLOCK / 32;
    int span, replicas;
    if (num_bins <= HIST_MAX_SHARED_BINS / warps - 1) {
        span = num_bins;                 // whole histogram fits with one copy per warp
        replicas = warps;
    } else {
        span = (num_bins <= HIST_MAX_SHARED_BINS - 1) ? num_bins : (HIST_MAX_SHARED_BINS - 1);
        replicas = HIST_MAX_SHARED_BINS / (span + 1);
        if (replicas < 1) replicas = 1;
        if (replicas > warps) replicas = warps;
    }
    const size_t shbytes = (size_t)replicas * (size_t)(span + 1) * sizeof(unsigned int);

    static int sm_count = 0;
    if (sm_count == 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) sm_count = prop.multiProcessorCount;
        if (sm_count <= 0) sm_count = 132;
    }
    const long long items = (n + 3) >> 2;
    long long want = (items + HIST_BLOCK - 1) / HIST_BLOCK;
    const long long blocks_per_sm = 1536 / HIST_BLOCK;
    const long long cap = (long long)sm_count * blocks_per_sm * HIST_WAVES;
    const int grid = (int)(want < 1 ? 1 : (want > cap ? cap : want));

    for (int base = 0; base < num_bins; base += span) {
        int cnt = num_bins - base;
        if (cnt > span) cnt = span;
        histogram_kernel<<<grid, HIST_BLOCK, shbytes, stream>>>(data, hist, n, base, cnt, span, replicas);
    }
}
