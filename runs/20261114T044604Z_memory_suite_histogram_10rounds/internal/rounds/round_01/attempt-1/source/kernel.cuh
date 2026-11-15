// Privatized histogram: int4 (16 B) loads + per-block shared-memory counters,
// so global atomic traffic drops from one per element to one per bin per block.
#pragma once
#include <cuda_runtime.h>

namespace hist_detail {

constexpr int    kBlock        = 256;
constexpr int    kUnroll       = 4;      // independent int4 loads in flight per thread
constexpr int    kBinsPerChunk = 2048;   // shared bins per block in the chunked path
constexpr size_t kSmemPathMax  = 32768;  // shared counters that still fit the one-pass path
constexpr int    kSmemPerSm    = 102400;
constexpr int    kThreadsPerSm = 1536;

__device__ __forceinline__ void add4(unsigned int* sh, int4 v) {
    atomicAdd(&sh[v.x], 1u);
    atomicAdd(&sh[v.y], 1u);
    atomicAdd(&sh[v.z], 1u);
    atomicAdd(&sh[v.w], 1u);
}

// One-pass path: all bins live in this block's shared memory.
__global__ __launch_bounds__(kBlock)
void histogram_vec_kernel(const int* __restrict__ data, unsigned int* __restrict__ hist,
                          long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    for (int b = threadIdx.x; b < num_bins; b += kBlock) sh[b] = 0u;
    __syncthreads();

    const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
    const long long nv = n >> 2;
    const long long stride = static_cast<long long>(gridDim.x) * kBlock;
    long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x;

    // Four loads issued before any of them is consumed -> more memory in flight.
    for (; i + 3 * stride < nv; i += kUnroll * stride) {
        int4 a = d4[i];
        int4 b = d4[i + stride];
        int4 c = d4[i + 2 * stride];
        int4 d = d4[i + 3 * stride];
        add4(sh, a);
        add4(sh, b);
        add4(sh, c);
        add4(sh, d);
    }
    for (; i < nv; i += stride) add4(sh, d4[i]);

    // Scalar tail: n not a multiple of 4.
    for (long long j = (nv << 2) + static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x;
         j < n; j += stride) {
        atomicAdd(&sh[data[j]], 1u);
    }

    __syncthreads();
    for (int b = threadIdx.x; b < num_bins; b += kBlock) {
        unsigned int cnt = sh[b];
        if (cnt) atomicAdd(&hist[b], cnt);
    }
}

// Same one-pass path but scalar, used only when the base pointer is not 16 B aligned.
__global__ __launch_bounds__(kBlock)
void histogram_scalar_kernel(const int* __restrict__ data, unsigned int* __restrict__ hist,
                             long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    for (int b = threadIdx.x; b < num_bins; b += kBlock) sh[b] = 0u;
    __syncthreads();

    const long long stride = static_cast<long long>(gridDim.x) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x; i < n; i += stride)
        atomicAdd(&sh[data[i]], 1u);

    __syncthreads();
    for (int b = threadIdx.x; b < num_bins; b += kBlock) {
        unsigned int cnt = sh[b];
        if (cnt) atomicAdd(&hist[b], cnt);
    }
}

// Too many bins for one shared array: blockIdx.y selects a slice of bins, the
// block counts only values inside that slice, so counts stay exact and the
// per-block result is merged with a single atomic per bin.
__global__ __launch_bounds__(kBlock)
void histogram_chunk_kernel(const int* __restrict__ data, unsigned int* __restrict__ hist,
                            long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    const int bin0 = blockIdx.y * kBinsPerChunk;
    const int span = min(kBinsPerChunk, num_bins - bin0);
    for (int b = threadIdx.x; b < span; b += kBlock) sh[b] = 0u;
    __syncthreads();

    const long long stride = static_cast<long long>(gridDim.x) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x; i < n; i += stride) {
        const int v = data[i] - bin0;
        if (static_cast<unsigned>(v) < static_cast<unsigned>(span)) atomicAdd(&sh[v], 1u);
    }

    __syncthreads();
    for (int b = threadIdx.x; b < span; b += kBlock) {
        unsigned int cnt = sh[b];
        if (cnt) atomicAdd(&hist[bin0 + b], cnt);
    }
}

}  // namespace hist_detail

inline void launch_histogram(const int* data, unsigned int* hist, long long n, int num_bins,
                             cudaStream_t stream) {
    cudaMemsetAsync(hist, 0, static_cast<size_t>(num_bins) * sizeof(unsigned int), stream);
    if (n <= 0 || num_bins <= 0) return;

    const size_t smem_bins = static_cast<size_t>(num_bins) * sizeof(unsigned int);
    if (smem_bins <= hist_detail::kSmemPathMax) {
        int per_sm = static_cast<int>(hist_detail::kSmemPerSm / (smem_bins + 1024));
        const int thread_cap = hist_detail::kThreadsPerSm / hist_detail::kBlock;
        if (per_sm > thread_cap) per_sm = thread_cap;
        if (per_sm < 1) per_sm = 1;

        long long grid = static_cast<long long>(per_sm) * 142;
        const long long chunk = static_cast<long long>(hist_detail::kBlock) *
                                hist_detail::kUnroll * 4;
        const long long work_blocks = (n + chunk - 1) / chunk;
        if (grid > work_blocks) grid = work_blocks;
        if (grid < 1) grid = 1;

        const bool aligned = (reinterpret_cast<unsigned long long>(data) & 15ull) == 0ull;
        if (aligned) {
            hist_detail::histogram_vec_kernel<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                               smem_bins, stream>>>(data, hist, n, num_bins);
        } else {
            hist_detail::histogram_scalar_kernel<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                                  smem_bins, stream>>>(data, hist, n, num_bins);
        }
    } else {
        const int chunks = (num_bins + hist_detail::kBinsPerChunk - 1) / hist_detail::kBinsPerChunk;
        const size_t chunk_smem = static_cast<size_t>(hist_detail::kBinsPerChunk) * sizeof(unsigned int);
        long long data_blocks = (n + static_cast<long long>(hist_detail::kBlock) * 4 - 1) /
                                (static_cast<long long>(hist_detail::kBlock) * 4);
        if (data_blocks > 512) data_blocks = 512;
        if (data_blocks < 1) data_blocks = 1;
        dim3 g(static_cast<unsigned>(data_blocks), static_cast<unsigned>(chunks), 1);
        hist_detail::histogram_chunk_kernel<<<g, hist_detail::kBlock, chunk_smem, stream>>>(
            data, hist, n, num_bins);
    }
}
