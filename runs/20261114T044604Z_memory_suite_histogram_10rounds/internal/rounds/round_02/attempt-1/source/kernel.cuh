// Histogram: shared privatized bins with per-lane replication (fewer shared-atomic
// replays), streaming 16 B loads, contiguous 16 KB block tiles so loads stay in
// flight, and one global atomicAdd per bin per block at the end.
#pragma once
#include <cuda_runtime.h>

namespace hist_detail {

constexpr int    kBlock        = 256;
constexpr int    kUnroll       = 4;                  // independent int4 loads per thread
constexpr int    kTile         = kBlock * kUnroll;   // int4 per block iteration (16 KB)
constexpr int    kBinsPerChunk = 2048;               // shared bins per block in the chunked path
constexpr size_t kSmemPathMax  = 32768;              // shared counters that still fit the one-pass path
constexpr int    kSmemPerSm    = 102400;
constexpr int    kThreadsPerSm = 1536;
constexpr int    kMaxCopies    = 8;                  // private copies of the bin array

__device__ __forceinline__ void add4(unsigned int* __restrict__ sh, int4 v) {
    atomicAdd(&sh[v.x], 1u);
    atomicAdd(&sh[v.y], 1u);
    atomicAdd(&sh[v.z], 1u);
    atomicAdd(&sh[v.w], 1u);
}

// Streaming (evict-first) 16 B load: every element is touched exactly once.
__device__ __forceinline__ int4 ld_stream(const int4* __restrict__ p) { return __ldcs(p); }

// Main kernel: one-pass path, all bins of this block live in shared memory.
__global__ __launch_bounds__(kBlock, 6)
void histogram_kernel(const int* __restrict__ data, unsigned int* __restrict__ hist,
                      long long n, int num_bins, int copies) {
    extern __shared__ unsigned int sh[];
    const int total = num_bins * copies;
    for (int b = threadIdx.x; b < total; b += kBlock) sh[b] = 0u;
    __syncthreads();

    // Each thread owns one private copy, so lanes that hit the same (hot) bin do
    // not serialise on one shared address.
    unsigned int* __restrict__ mine = sh + (threadIdx.x & (copies - 1)) * num_bins;

    const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
    const long long nv     = n >> 2;
    const long long nfull  = nv / kTile;              // whole tiles
    const long long stride = static_cast<long long>(gridDim.x) * kBlock;

    // Four 16 B loads issued before any is consumed; a block walks a contiguous
    // 16 KB tile per step so DRAM sees long sequential runs.
    for (long long t = blockIdx.x; t < nfull; t += gridDim.x) {
        const long long i = t * kTile + threadIdx.x;
        int4 v0 = ld_stream(d4 + i);
        int4 v1 = ld_stream(d4 + i + kBlock);
        int4 v2 = ld_stream(d4 + i + 2 * kBlock);
        int4 v3 = ld_stream(d4 + i + 3 * kBlock);
        add4(mine, v0);
        add4(mine, v1);
        add4(mine, v2);
        add4(mine, v3);
    }

    // Leftover int4 (n/4 not a multiple of the tile).
    for (long long i = nfull * kTile + static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x;
         i < nv; i += stride) {
        add4(mine, d4[i]);
    }
    // Scalar tail: n not a multiple of 4.
    for (long long j = (nv << 2) + static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x;
         j < n; j += stride) {
        atomicAdd(&mine[data[j]], 1u);
    }

    __syncthreads();
    // Fold the private copies, then one global atomic per non-empty bin.
    for (int b = threadIdx.x; b < num_bins; b += kBlock) {
        unsigned int cnt = 0u;
        for (int c = 0; c < copies; ++c) cnt += sh[c * num_bins + b];
        if (cnt) atomicAdd(&hist[b], cnt);
    }
}

// Same one-pass path but scalar, used only when the base pointer is not 16 B aligned.
__global__ __launch_bounds__(kBlock)
void histogram_kernel_scalar(const int* __restrict__ data, unsigned int* __restrict__ hist,
                             long long n, int num_bins, int copies) {
    extern __shared__ unsigned int sh[];
    const int total = num_bins * copies;
    for (int b = threadIdx.x; b < total; b += kBlock) sh[b] = 0u;
    __syncthreads();

    unsigned int* __restrict__ mine = sh + (threadIdx.x & (copies - 1)) * num_bins;

    const long long stride = static_cast<long long>(gridDim.x) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x; i < n; i += stride)
        atomicAdd(&mine[data[i]], 1u);

    __syncthreads();
    for (int b = threadIdx.x; b < num_bins; b += kBlock) {
        unsigned int cnt = 0u;
        for (int c = 0; c < copies; ++c) cnt += sh[c * num_bins + b];
        if (cnt) atomicAdd(&hist[b], cnt);
    }
}

// Too many bins for one shared array: blockIdx.y selects a slice of bins, the
// block counts only values inside that slice, so counts stay exact and the
// per-block result is merged with a single atomic per bin.
__global__ __launch_bounds__(kBlock)
void histogram_kernel_chunk(const int* __restrict__ data, unsigned int* __restrict__ hist,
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

    const size_t bin_bytes = static_cast<size_t>(num_bins) * sizeof(unsigned int);
    if (bin_bytes <= hist_detail::kSmemPathMax) {
        const int thread_cap = hist_detail::kThreadsPerSm / hist_detail::kBlock;
        const size_t per_block_budget =
            static_cast<size_t>(hist_detail::kSmemPerSm) / static_cast<size_t>(thread_cap);

        // Largest power-of-two replication that keeps the full 6 blocks/SM.
        int copies = 1;
        for (int c = hist_detail::kMaxCopies; c >= 1; c >>= 1) {
            if (bin_bytes * static_cast<size_t>(c) + 1024u <= per_block_budget) { copies = c; break; }
        }
        const size_t smem_bins = bin_bytes * static_cast<size_t>(copies);

        int per_sm = static_cast<int>(hist_detail::kSmemPerSm / (smem_bins + 1024u));
        if (per_sm > thread_cap) per_sm = thread_cap;
        if (per_sm < 1) per_sm = 1;

        long long grid = static_cast<long long>(per_sm) * 142;
        const long long tiles = ((n >> 2) + hist_detail::kTile - 1) / hist_detail::kTile;
        if (grid > tiles) grid = tiles;
        if (grid < 1) grid = 1;

        const bool aligned = (reinterpret_cast<unsigned long long>(data) & 15ull) == 0ull;
        if (aligned) {
            hist_detail::histogram_kernel<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                            smem_bins, stream>>>(data, hist, n, num_bins, copies);
        } else {
            hist_detail::histogram_kernel_scalar<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                                   bin_bytes, stream>>>(data, hist, n, num_bins, 1);
        }
    } else {
        const int chunks = (num_bins + hist_detail::kBinsPerChunk - 1) / hist_detail::kBinsPerChunk;
        const size_t chunk_smem = static_cast<size_t>(hist_detail::kBinsPerChunk) * sizeof(unsigned int);
        // Keep the total block count near one full wave so the per-bin global
        // atomics at the end stay few.
        long long data_blocks = 852 / chunks;
        if (data_blocks < 1) data_blocks = 1;
        const long long max_blocks = (n + static_cast<long long>(hist_detail::kBlock) * 4 - 1) /
                                     (static_cast<long long>(hist_detail::kBlock) * 4);
        if (data_blocks > max_blocks) data_blocks = max_blocks;
        if (data_blocks < 1) data_blocks = 1;
        dim3 g(static_cast<unsigned>(data_blocks), static_cast<unsigned>(chunks), 1);
        hist_detail::histogram_kernel_chunk<<<g, hist_detail::kBlock, chunk_smem, stream>>>(
            data, hist, n, num_bins);
    }
}
