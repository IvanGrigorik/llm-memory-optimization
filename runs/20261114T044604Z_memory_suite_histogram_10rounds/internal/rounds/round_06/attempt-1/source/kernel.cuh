// Histogram: 16 B evict-first streaming loads driven by a two-tile software pipeline
// (the next tile's load is issued before the current tile is consumed, so a DRAM
// request is always in flight and the first tile's load overlaps the shared-memory
// clear), per-block shared-memory privatized bins, and a strictly hierarchical
// merge: exactly one global atomicAdd per non-empty bin per block.
#pragma once
#include <cuda_runtime.h>

namespace hist_detail {

constexpr int    kBlock        = 512;     // 3 blocks/SM = 48 warps/SM
constexpr int    kTile         = kBlock;  // one int4 per thread per step (8 KB tile)
constexpr int    kBinsPerChunk = 8192;    // chunked path: 32 KB of shared bins
constexpr size_t kSmemPathMax  = 32768;   // counter bytes that fit the one-pass path
constexpr int    kSms          = 142;
constexpr int    kBlocksPerSm  = 3;

__device__ __forceinline__ void add4(unsigned int* __restrict__ sh, int4 v) {
    atomicAdd(&sh[v.x], 1u);
    atomicAdd(&sh[v.y], 1u);
    atomicAdd(&sh[v.z], 1u);
    atomicAdd(&sh[v.w], 1u);
}

// Evict-first load: every element is touched exactly once, no reuse in L2.
__device__ __forceinline__ int4 ld_stream(const int4* __restrict__ p) { return __ldcs(p); }

// Main kernel: one-pass path, all bins of this block live in shared memory.
__global__ __launch_bounds__(kBlock, kBlocksPerSm)
void histogram_kernel(const int* __restrict__ data, unsigned int* __restrict__ hist,
                      long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
    const long long nv    = n >> 2;
    const long long nfull = nv / kTile;            // whole 8 KB tiles
    const long long g     = gridDim.x;
    const int       tid   = threadIdx.x;

    // Two tiles live in registers (ping-pong): the load for the next tile is
    // issued before the current tile is consumed, so one 16 B request per thread
    // stays in flight across the whole stream. The very first load is issued
    // above the shared-memory clear so it overlaps the setup.
    int4 a = make_int4(0, 0, 0, 0);
    int4 b = make_int4(0, 0, 0, 0);
    const long long t0 = static_cast<long long>(blockIdx.x);
    const bool start = t0 < nfull;
    if (start) a = ld_stream(d4 + t0 * kTile + tid);

    for (int bin = tid; bin < num_bins; bin += kBlock) sh[bin] = 0u;
    __syncthreads();

    long long t = t0;
    if (start) {
        for (;;) {
            const long long t1 = t + g;
            const bool h1 = t1 < nfull;
            if (h1) b = ld_stream(d4 + t1 * kTile + tid);
            add4(sh, a);
            if (!h1) break;
            const long long t2 = t1 + g;
            const bool h2 = t2 < nfull;
            if (h2) a = ld_stream(d4 + t2 * kTile + tid);
            add4(sh, b);
            if (!h2) break;
            t = t2;
        }
    }

    const long long gstr = g * kBlock;
    // Leftover int4 (n/4 not a multiple of the tile).
    for (long long i = nfull * kTile + static_cast<long long>(blockIdx.x) * kBlock + tid;
         i < nv; i += gstr) {
        add4(sh, ld_stream(d4 + i));
    }
    // Scalar tail: n not a multiple of 4.
    for (long long j = (nv << 2) + static_cast<long long>(blockIdx.x) * kBlock + tid;
         j < n; j += gstr) {
        atomicAdd(&sh[data[j]], 1u);
    }

    __syncthreads();
    // Block already holds the full per-block reduction: one global atomic per bin.
    for (int bin = tid; bin < num_bins; bin += kBlock) {
        const unsigned int cnt = sh[bin];
        if (cnt) atomicAdd(&hist[bin], cnt);
    }
}

// Same one-pass path but scalar, used only when the base pointer is not 16 B aligned.
__global__ __launch_bounds__(kBlock, kBlocksPerSm)
void histogram_kernel_scalar(const int* __restrict__ data, unsigned int* __restrict__ hist,
                             long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    for (int bin = threadIdx.x; bin < num_bins; bin += kBlock) sh[bin] = 0u;
    __syncthreads();

    const long long gstr = static_cast<long long>(gridDim.x) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x; i < n; i += gstr)
        atomicAdd(&sh[data[i]], 1u);

    __syncthreads();
    for (int bin = threadIdx.x; bin < num_bins; bin += kBlock) {
        const unsigned int cnt = sh[bin];
        if (cnt) atomicAdd(&hist[bin], cnt);
    }
}

// Too many bins for one shared array: blockIdx.y selects a slice of bins, the
// block counts only values inside that slice, so counts stay exact and the
// per-block result is merged with a single atomic per bin.
__global__ __launch_bounds__(kBlock, kBlocksPerSm)
void histogram_kernel_chunk(const int* __restrict__ data, unsigned int* __restrict__ hist,
                            long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    const int bin0 = blockIdx.y * kBinsPerChunk;
    const int span = min(kBinsPerChunk, num_bins - bin0);
    for (int bin = threadIdx.x; bin < span; bin += kBlock) sh[bin] = 0u;
    __syncthreads();

    const long long gstr = static_cast<long long>(gridDim.x) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + threadIdx.x; i < n; i += gstr) {
        const int v = data[i] - bin0;
        if (static_cast<unsigned>(v) < static_cast<unsigned>(span)) atomicAdd(&sh[v], 1u);
    }

    __syncthreads();
    for (int bin = threadIdx.x; bin < span; bin += kBlock) {
        const unsigned int cnt = sh[bin];
        if (cnt) atomicAdd(&hist[bin0 + bin], cnt);
    }
}

}  // namespace hist_detail

inline void launch_histogram(const int* data, unsigned int* hist, long long n, int num_bins,
                             cudaStream_t stream) {
    cudaMemsetAsync(hist, 0, static_cast<size_t>(num_bins) * sizeof(unsigned int), stream);
    if (n <= 0 || num_bins <= 0) return;

    const size_t bin_bytes = static_cast<size_t>(num_bins) * sizeof(unsigned int);
    if (bin_bytes <= hist_detail::kSmemPathMax) {
        // One full wave of resident blocks, so the per-bin global atomics of the
        // merge stay few and every SM carries the same number of blocks.
        long long grid = static_cast<long long>(hist_detail::kSms) * hist_detail::kBlocksPerSm;
        const long long tiles = ((n >> 2) + hist_detail::kTile - 1) / hist_detail::kTile;
        if (grid > tiles) grid = tiles;
        if (grid < 1) grid = 1;

        const bool aligned = (reinterpret_cast<unsigned long long>(data) & 15ull) == 0ull;
        if (aligned) {
            hist_detail::histogram_kernel<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                            bin_bytes, stream>>>(data, hist, n, num_bins);
        } else {
            hist_detail::histogram_kernel_scalar<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                                   bin_bytes, stream>>>(data, hist, n, num_bins);
        }
    } else {
        const int chunks = (num_bins + hist_detail::kBinsPerChunk - 1) / hist_detail::kBinsPerChunk;
        const size_t chunk_smem = static_cast<size_t>(hist_detail::kBinsPerChunk) * sizeof(unsigned int);
        // About one full wave of blocks in total, so the per-bin global atomics
        // of the multi-pass path stay few.
        long long data_blocks = (hist_detail::kSms * hist_detail::kBlocksPerSm) / chunks;
        const long long max_blocks = (n + static_cast<long long>(hist_detail::kBlock) * 4 - 1) /
                                     (static_cast<long long>(hist_detail::kBlock) * 4);
        if (data_blocks > max_blocks) data_blocks = max_blocks;
        if (data_blocks < 1) data_blocks = 1;
        dim3 g(static_cast<unsigned>(data_blocks), static_cast<unsigned>(chunks), 1);
        hist_detail::histogram_kernel_chunk<<<g, hist_detail::kBlock, chunk_smem, stream>>>(
            data, hist, n, num_bins);
    }
}
