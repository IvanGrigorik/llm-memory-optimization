// Histogram, round 3 rebuilt. Reuse: each element is streamed exactly once, so the
// only reuse structure is the per-block shared bin array -- it stays privatized in
// shared memory and is reused by every element of the block, and the merge stays
// strictly hierarchical (one global atomicAdd per non-empty bin per block).
// Latency: each block owns one contiguous, evenly sized slice of the int4 stream
// (all blocks finish together), four independent 16 B evict-first loads are in
// flight per thread, and the first batch is hoisted above the shared clear so DRAM
// requests overlap the block setup.
#pragma once
#include <cuda_runtime.h>

namespace hist_detail {

constexpr int    kBlock        = 512;             // 3 blocks/SM = 48 warps/SM
constexpr int    kVec          = 4;               // independent int4 loads per thread
constexpr int    kStep         = kBlock * kVec;   // int4 per block step (32 KB)
constexpr int    kBinsPerChunk = 4096;            // shared bins in the chunked path (16 KB)
constexpr size_t kSmemPathMax  = 32768;           // counter bytes that fit the one-pass path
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
    const int       tid = threadIdx.x;
    const long long nv  = n >> 2;                 // int4 elements
    const long long g   = gridDim.x;
    const long long bx  = blockIdx.x;

    // Even contiguous split of the int4 range: each block gets base or base+1
    // int4, so the tail of the stream is not carried by a few blocks.
    const long long base = nv / g;
    const long long rem  = nv - base * g;
    const long long b0   = bx * base + (bx < rem ? bx : rem);
    const long long b1   = b0 + base + (bx < rem ? 1 : 0);

    // First four 16 B loads issued before the shared clear + barrier so the DRAM
    // requests are already in flight while the block initialises its bins.
    long long i = b0;
    const bool pre = (i + kStep <= b1);
    int4 v0, v1, v2, v3;
    if (pre) {
        const long long j = i + tid;
        v0 = ld_stream(d4 + j);
        v1 = ld_stream(d4 + j + kBlock);
        v2 = ld_stream(d4 + j + 2 * kBlock);
        v3 = ld_stream(d4 + j + 3 * kBlock);
    }

    for (int bin = tid; bin < num_bins; bin += kBlock) sh[bin] = 0u;
    __syncthreads();

    if (pre) {
        add4(sh, v0);
        add4(sh, v1);
        add4(sh, v2);
        add4(sh, v3);
        i += kStep;
    }

    // Four independent 16 B loads are in flight before the first is consumed.
    for (; i + kStep <= b1; i += kStep) {
        const long long j = i + tid;
        const int4 a0 = ld_stream(d4 + j);
        const int4 a1 = ld_stream(d4 + j + kBlock);
        const int4 a2 = ld_stream(d4 + j + 2 * kBlock);
        const int4 a3 = ld_stream(d4 + j + 3 * kBlock);
        add4(sh, a0);
        add4(sh, a1);
        add4(sh, a2);
        add4(sh, a3);
    }
    // Ragged end of this block's slice (< kStep int4), still fully coalesced.
    for (long long j = i + tid; j < b1; j += kBlock) {
        add4(sh, ld_stream(d4 + j));
    }

    // Scalar tail: n not a multiple of 4.
    const long long gstr = g * kBlock;
    for (long long k = (nv << 2) + bx * kBlock + tid; k < n; k += gstr) {
        atomicAdd(&sh[data[k]], 1u);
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
        // One wave of resident blocks; the per-block slice is sized so every block
        // carries the same number of int4 (within one), keeping DRAM saturated
        // until the very end.
        long long grid = static_cast<long long>(hist_detail::kSms) * hist_detail::kBlocksPerSm;
        const long long nv = n >> 2;
        const long long units = (nv + hist_detail::kBlock - 1) / hist_detail::kBlock;
        if (grid > units) grid = units;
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
