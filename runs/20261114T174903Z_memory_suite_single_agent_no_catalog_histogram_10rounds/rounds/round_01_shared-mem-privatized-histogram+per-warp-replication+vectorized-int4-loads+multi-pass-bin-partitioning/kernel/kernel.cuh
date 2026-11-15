// Privatized shared-memory histogram. Only this file is editable.
#pragma once
#include <cuda_runtime.h>

#define HIST_BLOCK 256
#define HIST_MAX_SHARED_BINS 11776   /* 46 KiB of uint counters, stays under the 48 KiB static limit */

// One shared-memory histogram copy per warp (replicas), int4 vector loads,
// grid-stride loop, branch-free bin folding into a per-replica scratch slot,
// and one global atomicAdd per bin per block at the very end.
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

    // clear this warp's private copy (span counters + 1 scratch slot)
    for (int b = lane; b < span + 1; b += 32) my[b] = 0u;
    __syncthreads();

    const long long stride = (long long)gridDim.x * HIST_BLOCK;
    const long long idx0 = (long long)blockIdx.x * HIST_BLOCK + tid;

    if ((reinterpret_cast<unsigned long long>(data) & 15ULL) == 0ULL) {
        const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
        const long long n4 = n >> 2;
        for (long long i = idx0; i < n4; i += stride) {
            const int4 v = d4[i];
            atomicAdd(&my[min((unsigned int)(v.x - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(v.y - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(v.z - bin_base), span_u)], 1u);
            atomicAdd(&my[min((unsigned int)(v.w - bin_base), span_u)], 1u);
        }
        // tail of at most 3 elements
        for (long long i = (n4 << 2) + idx0; i < n; i += stride) {
            const int v = data[i];
            atomicAdd(&my[min((unsigned int)(v - bin_base), span_u)], 1u);
        }
    } else {
        for (long long i = idx0; i < n; i += stride) {
            const int v = data[i];
            atomicAdd(&my[min((unsigned int)(v - bin_base), span_u)], 1u);
        }
    }

    __syncthreads();
    // fold replicas and publish one global atomic per bin per block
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
    const long long cap = (long long)sm_count * 6;
    const int grid = (int)(want < 1 ? 1 : (want > cap ? cap : want));

    // bin-partitioned passes: each pass covers a window that fits in shared memory
    for (int base = 0; base < num_bins; base += span) {
        int cnt = num_bins - base;
        if (cnt > span) cnt = span;
        histogram_kernel<<<grid, HIST_BLOCK, shbytes, stream>>>(data, hist, n, base, cnt, span, replicas);
    }
}
