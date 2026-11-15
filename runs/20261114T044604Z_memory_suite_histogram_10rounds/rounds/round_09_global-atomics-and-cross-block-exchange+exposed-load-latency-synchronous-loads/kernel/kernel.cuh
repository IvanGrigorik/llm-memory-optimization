// Histogram: 16 B evict-first streaming loads, four independent loads in flight per
// thread with the first batch hoisted above the shared-memory clear + __syncthreads
// so DRAM requests overlap the block setup. Each block now owns one contiguous,
// evenly sized slice of the int4 stream (all blocks finish together, no idle tail),
// bins stay privatized in shared memory and the merge stays strictly hierarchical:
// exactly one global atomicAdd per non-empty bin per block.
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

    // Even contiguous split of the int4 stream: each block owns base or base+1
    // int4, so all blocks finish at the same time and the tail of the stream is
    // not carried by a few blocks while the rest of the GPU idles.
    const long long base = nv / g;
    const long long rem  = nv - base * g;
    const long long b0   = bx * base + (bx < rem ? bx : rem);
    const long long b1   = b0 + base + (bx < rem ? 1 : 0);

    // Hoist the first step's four 16 B loads above the clear + barrier so the
    // memory requests are already in flight while shared memory is initialised.
    int4 v[kVec];
    const bool pre = (b1 - b0) >= kStep;
    if (pre) {
        const long long j = b0 + tid;
#pragma unroll
        for (int k = 0; k < kVec; ++k) v[k] = ld_stream(d4 + j + k * kBlock);
    }

    for (int bin = tid; bin < num_bins; bin += kBlock) sh[bin] = 0u;
    __syncthreads();

    if (pre) {
#pragma unroll
        for (int k = 0; k < kVec; ++k) add4(sh, v[k]);

        // Four independent 16 B loads are in flight before the first is consumed.
        long long i = b0 + kStep;
        for (; i + kStep <= b1; i += kStep) {
            const long long j = i + tid;
#pragma unroll
            for (int k = 0; k < kVec; ++k) v[k] = ld_stream(d4 + j + k * kBlock);
#pragma unroll
            for (int k = 0; k < kVec; ++k) add4(sh, v[k]);
        }
        // Ragged end of this block's slice (< kStep int4), still fully coalesced.
        for (long long j = i + tid; j < b1; j += kBlock) add4(sh, ld_stream(d4 + j));
    } else {
        // Tiny slice (only when nv/g < kStep): plain coalesced walk, no guards lost.
        for (long long j = b0 + tid; j < b1; j += kBlock) add4(sh, ld_stream(d4 + j));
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
// per-block result is merged with a single atomic per bin. Loads are vectorized
// (16 B) when the base pointer allows it, so this path is also bandwidth-bound.
__global__ __launch_bounds__(kBlock, kBlocksPerSm)
void histogram_kernel_chunk(const int* __restrict__ data, unsigned int* __restrict__ hist,
                            long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    const int bin0 = blockIdx.y * kBinsPerChunk;
    const int span = min(kBinsPerChunk, num_bins - bin0);
    const unsigned uspan = static_cast<unsigned>(span);
    for (int bin = threadIdx.x; bin < span; bin += kBlock) sh[bin] = 0u;
    __syncthreads();

    const long long bx   = blockIdx.x;
    const long long gstr = static_cast<long long>(gridDim.x) * kBlock;
    const long long nv   = n >> 2;
    const bool aligned   = (reinterpret_cast<unsigned long long>(data) & 15ull) == 0ull;

    if (aligned) {
        const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
        for (long long i = bx * kBlock + threadIdx.x; i < nv; i += gstr) {
            const int4 v = ld_stream(d4 + i);
            const int a0 = v.x - bin0;
            const int a1 = v.y - bin0;
            const int a2 = v.z - bin0;
            const int a3 = v.w - bin0;
            if (static_cast<unsigned>(a0) < uspan) atomicAdd(&sh[a0], 1u);
            if (static_cast<unsigned>(a1) < uspan) atomicAdd(&sh[a1], 1u);
            if (static_cast<unsigned>(a2) < uspan) atomicAdd(&sh[a2], 1u);
            if (static_cast<unsigned>(a3) < uspan) atomicAdd(&sh[a3], 1u);
        }
        for (long long k = (nv << 2) + bx * kBlock + threadIdx.x; k < n; k += gstr) {
            const int v = data[k] - bin0;
            if (static_cast<unsigned>(v) < uspan) atomicAdd(&sh[v], 1u);
        }
    } else {
        for (long long k = bx * kBlock + threadIdx.x; k < n; k += gstr) {
            const int v = data[k] - bin0;
            if (static_cast<unsigned>(v) < uspan) atomicAdd(&sh[v], 1u);
        }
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
        // carries the same number of int4 (within one), keeping DRAM saturated to
        // the very end and keeping the merge at one global atomic per bin per block.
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
