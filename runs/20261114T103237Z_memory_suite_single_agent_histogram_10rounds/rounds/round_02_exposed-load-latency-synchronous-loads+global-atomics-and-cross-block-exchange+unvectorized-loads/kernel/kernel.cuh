// Shared-memory privatized histogram with per-lane replication.
// Only this file is editable.
#pragma once
#include <cuda_runtime.h>

#define HIST_THREADS 512

// repl copies of the bin array laid out as smem[copy * (num_bins+1) + bin]:
// atomics land in 32 different banks, the merge reads back conflict free.
// Round 2: the grid-stride loop is unrolled by two so each thread has two
// independent int4 loads in flight before the shared atomics consume them.
__global__ __launch_bounds__(HIST_THREADS, 3)
void histogram_kernel(const int* __restrict__ data,
                      unsigned int* __restrict__ hist,
                      long long n, long long n4,
                      int num_bins, int repl, int stride)
{
    extern __shared__ unsigned int smem[];
    const int tid = threadIdx.x;
    const int total = repl * stride;
    for (int i = tid; i < total; i += HIST_THREADS) smem[i] = 0u;
    __syncthreads();

    const int r = tid & (repl - 1);
    unsigned int* mine = smem + r * stride;

    const long long step = (long long)gridDim.x * HIST_THREADS;
    const long long base = (long long)blockIdx.x * HIST_THREADS + tid;
    const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);

    long long i = base;
    for (; i + step < n4; i += 2 * step) {
        const int4 a = d4[i];
        const int4 b = d4[i + step];
        atomicAdd(&mine[a.x], 1u);
        atomicAdd(&mine[a.y], 1u);
        atomicAdd(&mine[a.z], 1u);
        atomicAdd(&mine[a.w], 1u);
        atomicAdd(&mine[b.x], 1u);
        atomicAdd(&mine[b.y], 1u);
        atomicAdd(&mine[b.z], 1u);
        atomicAdd(&mine[b.w], 1u);
    }
    for (; i < n4; i += step) {
        const int4 a = d4[i];
        atomicAdd(&mine[a.x], 1u);
        atomicAdd(&mine[a.y], 1u);
        atomicAdd(&mine[a.z], 1u);
        atomicAdd(&mine[a.w], 1u);
    }
    // scalar tail (also the whole array when the base pointer is unaligned)
    for (long long j = (n4 << 2) + base; j < n; j += step) {
        atomicAdd(&mine[data[j]], 1u);
    }
    __syncthreads();

    for (int b = tid; b < num_bins; b += HIST_THREADS) {
        unsigned int s = 0;
        for (int l = 0; l < repl; ++l) s += smem[l * stride + b];
        if (s) atomicAdd(&hist[b], s);
    }
}

// Fallback for bin counts that do not fit in shared memory: vectorized loads,
// one global atomic per element (values are spread out, so contention is low).
__global__ void histogram_kernel_global(const int* __restrict__ data,
                                        unsigned int* __restrict__ hist,
                                        long long n, long long n4)
{
    const long long step = (long long)gridDim.x * blockDim.x;
    const long long base = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int4* __restrict__ d4 = reinterpret_cast<const int4*>(data);
    for (long long i = base; i < n4; i += step) {
        const int4 v = d4[i];
        atomicAdd(&hist[v.x], 1u);
        atomicAdd(&hist[v.y], 1u);
        atomicAdd(&hist[v.z], 1u);
        atomicAdd(&hist[v.w], 1u);
    }
    for (long long j = (n4 << 2) + base; j < n; j += step) {
        atomicAdd(&hist[data[j]], 1u);
    }
}

inline void launch_histogram(const int* data, unsigned int* hist, long long n, int num_bins, cudaStream_t stream) {
    if (num_bins > 0)
        cudaMemsetAsync(hist, 0, static_cast<size_t>(num_bins) * sizeof(unsigned int), stream);
    if (n <= 0 || num_bins <= 0) return;

    const bool aligned = ((reinterpret_cast<unsigned long long>(data) & 15ull) == 0ull);
    const long long n4 = aligned ? (n >> 2) : 0;

    int repl = 0;
    if (num_bins <= 256) repl = 32;
    else if (num_bins <= 1024) repl = 8;
    else if (num_bins <= 4096) repl = 2;
    else if (num_bins <= 8192) repl = 1;

    const long long work = (n4 > 0) ? n4 : n;

    if (repl > 0) {
        const int stride = num_bins + 1;
        const size_t shbytes = (size_t)repl * (size_t)stride * sizeof(unsigned int);
        int bpsm = (int)(102400u / (shbytes + 1024u));
        if (bpsm > 3) bpsm = 3;          // 512 threads * 3 = 1536 = max threads/SM
        if (bpsm < 1) bpsm = 1;
        long long need = (work + HIST_THREADS - 1) / HIST_THREADS;
        if (need < 1) need = 1;
        const long long cap = 142LL * bpsm;
        const int blocks = (int)(need < cap ? need : cap);
        histogram_kernel<<<blocks, HIST_THREADS, shbytes, stream>>>(
            data, hist, n, n4, num_bins, repl, stride);
    } else {
        const int threads = 256;
        long long need = (work + threads - 1) / threads;
        if (need < 1) need = 1;
        const long long cap = 142LL * 8;
        const int blocks = (int)(need < cap ? need : cap);
        histogram_kernel_global<<<blocks, threads, 0, stream>>>(data, hist, n, n4);
    }
}
