// Histogram: 16 B evict-first streaming loads issued four-at-a-time (32 KB block
// tiles), per-block shared-memory privatized bins replicated into padded per-lane
// copies so the hot central bins stop serialising on one shared address/bank, and
// a strictly hierarchical merge: exactly one global atomicAdd per non-empty bin per
// block from one wave of 426 blocks.
#pragma once
#include <cuda_runtime.h>

namespace hist_detail {

constexpr int    kBlock        = 512;                  // 3 blocks/SM = 48 warps/SM
constexpr int    kVec          = 4;                    // independent int4 loads per thread
constexpr int    kTile         = kBlock * kVec;        // int4 per block tile (32 KB)
constexpr int    kBinsPerChunk = 8192;                 // shared bins in the chunked path (32 KB)
constexpr size_t kSmemPathMax  = 32768;                // counter bytes that fit the one-pass path
constexpr size_t kSmemBudget   = 33000;                // per-block budget that keeps 3 blocks/SM
constexpr int    kSms          = 142;
constexpr int    kBlocksPerSm  = 3;

// Replication factor of the shared counters: the largest power of two (<= 8) whose
// padded copies still keep 3 blocks resident per SM.
__host__ __device__ __forceinline__ int copies_for(int num_bins) {
    for (int c = 8; c > 1; c >>= 1)
        if ((long long)c * (num_bins + 1) * 4 <= (long long)kSmemBudget) return c;
    return 1;
}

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
    const int tid    = threadIdx.x;
    const int copies = copies_for(num_bins);
    const int stride = num_bins + 1;                  // +1 word rotates each copy's banks

    for (int i = tid; i < copies * stride; i += kBlock) sh[i] = 0u;
    __syncthreads();

    // Lane-private counter array: lanes that hit the same (hot) bin land on
    // different banks, so the shared atomic is not replayed.
    unsigned int* __restrict__ my = sh + (tid & (copies - 1)) * stride;

    const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
    const long long nv    = n >> 2;
    const long long nfull = nv / kTile;               // whole 32 KB tiles
    const long long gstr  = static_cast<long long>(gridDim.x) * kBlock;

    // Four independent 16 B loads are in flight before the first one is consumed.
    for (long long t = blockIdx.x; t < nfull; t += gridDim.x) {
        const long long i = t * kTile + tid;
        const int4 v0 = ld_stream(d4 + i);
        const int4 v1 = ld_stream(d4 + i + kBlock);
        const int4 v2 = ld_stream(d4 + i + 2 * kBlock);
        const int4 v3 = ld_stream(d4 + i + 3 * kBlock);
        add4(my, v0);
        add4(my, v1);
        add4(my, v2);
        add4(my, v3);
    }

    // Leftover int4 (n/4 not a multiple of the tile).
    for (long long i = nfull * kTile + static_cast<long long>(blockIdx.x) * kBlock + tid;
         i < nv; i += gstr) {
        add4(my, ld_stream(d4 + i));
    }
    // Scalar tail: n not a multiple of 4.
    for (long long j = (nv << 2) + static_cast<long long>(blockIdx.x) * kBlock + tid;
         j < n; j += gstr) {
        atomicAdd(&my[data[j]], 1u);
    }

    __syncthreads();
    // Fold the private copies in shared memory, then exactly one global atomic per
    // non-empty bin: the cross-block exchange stays one wave of 426 blocks.
    for (int b = tid; b < num_bins; b += kBlock) {
        unsigned int cnt = 0u;
        for (int c = 0; c < copies; ++c) cnt += sh[c * stride + b];
        if (cnt) atomicAdd(&hist[b], cnt);
    }
}

// Same one-pass path but scalar, used only when the base pointer is not 16 B aligned.
__global__ __launch_bounds__(kBlock, kBlocksPerSm)
void histogram_kernel_scalar(const int* __restrict__ data, unsigned int* __restrict__ hist,
                             long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    const int tid    = threadIdx.x;
    const int copies = copies_for(num_bins);
    const int stride = num_bins + 1;

    for (int i = tid; i < copies * stride; i += kBlock) sh[i] = 0u;
    __syncthreads();

    unsigned int* __restrict__ my = sh + (tid & (copies - 1)) * stride;
    const long long gstr = static_cast<long long>(gridDim.x) * kBlock;
    for (long long i = static_cast<long long>(blockIdx.x) * kBlock + tid; i < n; i += gstr)
        atomicAdd(&my[data[i]], 1u);

    __syncthreads();
    for (int b = tid; b < num_bins; b += kBlock) {
        unsigned int cnt = 0u;
        for (int c = 0; c < copies; ++c) cnt += sh[c * stride + b];
        if (cnt) atomicAdd(&hist[b], cnt);
    }
}

// Too many bins for one shared array: blockIdx.y selects a slice of bins, the block
// counts only values inside that slice, so counts stay exact and the per-block result
// is merged with a single global atomic per bin. Slices are 32 KB of bins (8 passes
// for 65536 bins) and the stream is read with 16 B vectors, so the redundant passes
// and the per-bin global atomics both stay small.
__global__ __launch_bounds__(kBlock, kBlocksPerSm)
void histogram_kernel_chunk(const int* __restrict__ data, unsigned int* __restrict__ hist,
                            long long n, int num_bins) {
    extern __shared__ unsigned int sh[];
    const int bin0 = blockIdx.y * kBinsPerChunk;
    const int span = min(kBinsPerChunk, num_bins - bin0);
    const unsigned int uspan = static_cast<unsigned int>(span);
    for (int b = threadIdx.x; b < span; b += kBlock) sh[b] = 0u;
    __syncthreads();

    const long long bx   = blockIdx.x;
    const long long gstr = static_cast<long long>(gridDim.x) * kBlock;
    const long long nv   = n >> 2;

    if ((reinterpret_cast<unsigned long long>(data) & 15ull) == 0ull) {
        const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
        for (long long i = bx * kBlock + threadIdx.x; i < nv; i += gstr) {
            const int4 v = ld_stream(d4 + i);
            const int a0 = v.x - bin0;
            const int a1 = v.y - bin0;
            const int a2 = v.z - bin0;
            const int a3 = v.w - bin0;
            if (static_cast<unsigned int>(a0) < uspan) atomicAdd(&sh[a0], 1u);
            if (static_cast<unsigned int>(a1) < uspan) atomicAdd(&sh[a1], 1u);
            if (static_cast<unsigned int>(a2) < uspan) atomicAdd(&sh[a2], 1u);
            if (static_cast<unsigned int>(a3) < uspan) atomicAdd(&sh[a3], 1u);
        }
        for (long long k = (nv << 2) + bx * kBlock + threadIdx.x; k < n; k += gstr) {
            const int v = data[k] - bin0;
            if (static_cast<unsigned int>(v) < uspan) atomicAdd(&sh[v], 1u);
        }
    } else {
        for (long long k = bx * kBlock + threadIdx.x; k < n; k += gstr) {
            const int v = data[k] - bin0;
            if (static_cast<unsigned int>(v) < uspan) atomicAdd(&sh[v], 1u);
        }
    }

    __syncthreads();
    for (int b = threadIdx.x; b < span; b += kBlock) {
        const unsigned int cnt = sh[b];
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
        const int copies = hist_detail::copies_for(num_bins);
        const size_t smem = static_cast<size_t>(copies) * (num_bins + 1) * sizeof(unsigned int);
        // One wave of resident blocks, so the per-bin global atomics stay few.
        long long grid = static_cast<long long>(hist_detail::kSms) * hist_detail::kBlocksPerSm;
        const long long tiles = ((n >> 2) + hist_detail::kTile - 1) / hist_detail::kTile;
        if (grid > tiles) grid = tiles;
        if (grid < 1) grid = 1;

        const bool aligned = (reinterpret_cast<unsigned long long>(data) & 15ull) == 0ull;
        if (aligned) {
            hist_detail::histogram_kernel<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                            smem, stream>>>(data, hist, n, num_bins);
        } else {
            hist_detail::histogram_kernel_scalar<<<static_cast<unsigned>(grid), hist_detail::kBlock,
                                                   smem, stream>>>(data, hist, n, num_bins);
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
