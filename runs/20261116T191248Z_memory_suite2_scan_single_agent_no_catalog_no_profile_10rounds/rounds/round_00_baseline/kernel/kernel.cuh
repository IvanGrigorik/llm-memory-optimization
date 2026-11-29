// Baseline device-wide inclusive scan. Only this file is editable.
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 512;
constexpr int SCAN_TILE = 2 * SCAN_THREADS;  // elements per block

// Textbook work-efficient (Blelloch) scan of one 1024-element tile in shared memory: up-sweep, clear the root,
// down-sweep, then add the element back for an inclusive result. The strided tree indices cause shared-memory bank
// conflicts. block_sums (if not null) receives each tile's total.
__global__ void scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
                            unsigned int* __restrict__ block_sums, long long n) {
    __shared__ unsigned int temp[SCAN_TILE];
    const int t = threadIdx.x;
    const long long base = static_cast<long long>(blockIdx.x) * SCAN_TILE;
    const long long i0 = base + 2 * t, i1 = i0 + 1;
    const unsigned int a = i0 < n ? in[i0] : 0u, b = i1 < n ? in[i1] : 0u;
    temp[2 * t] = a;
    temp[2 * t + 1] = b;
    int offset = 1;
    for (int d = SCAN_TILE / 2; d > 0; d >>= 1) {
        __syncthreads();
        if (t < d) temp[offset * (2 * t + 2) - 1] += temp[offset * (2 * t + 1) - 1];
        offset <<= 1;
    }
    if (t == 0) {
        if (block_sums) block_sums[blockIdx.x] = temp[SCAN_TILE - 1];
        temp[SCAN_TILE - 1] = 0u;
    }
    for (int d = 1; d < SCAN_TILE; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (t < d) {
            const int ai = offset * (2 * t + 1) - 1, bi = offset * (2 * t + 2) - 1;
            const unsigned int x = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += x;
        }
    }
    __syncthreads();
    if (i0 < n) out[i0] = temp[2 * t] + a;
    if (i1 < n) out[i1] = temp[2 * t + 1] + b;
}

// Adds the inclusive total of all earlier tiles to every element of tile blockIdx.x.
__global__ void add_tile_offsets(unsigned int* __restrict__ out, const unsigned int* __restrict__ scanned_sums,
                                 long long n) {
    if (blockIdx.x == 0) return;
    const unsigned int offset = scanned_sums[blockIdx.x - 1];
    const long long base = static_cast<long long>(blockIdx.x) * SCAN_TILE;
    for (int j = threadIdx.x; j < SCAN_TILE; j += blockDim.x)
        if (base + j < n) out[base + j] += offset;
}

// Scan tiles, recursively scan the tile totals, add them back: three passes over the data.
inline void scan_recursive(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    const long long tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    if (tiles == 1) {
        scan_kernel<<<1, SCAN_THREADS, 0, stream>>>(in, out, nullptr, n);
        return;
    }
    unsigned int* sums = nullptr;
    cudaMallocAsync(&sums, 2 * tiles * sizeof(unsigned int), stream);
    unsigned int* scanned = sums + tiles;
    scan_kernel<<<static_cast<unsigned>(tiles), SCAN_THREADS, 0, stream>>>(in, out, sums, n);
    scan_recursive(sums, scanned, tiles, stream);
    add_tile_offsets<<<static_cast<unsigned>(tiles), SCAN_THREADS, 0, stream>>>(out, scanned, n);
    cudaFreeAsync(sums, stream);
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n > 0) scan_recursive(in, out, n, stream);
}
