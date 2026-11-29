// Baseline EmbeddingBag with sum pooling. Only this file is editable.
#pragma once
#include <cuda_runtime.h>

// One thread per bag. For each output dimension d the thread re-walks the bag's indices, so indices are re-read dim
// times, and neighbouring threads gather from unrelated table rows, so a warp's loads and stores are scattered.
__global__ void embedding_bag_kernel(const float* __restrict__ table, const int* __restrict__ indices,
                                     const int* __restrict__ offsets, float* __restrict__ out, int dim, int num_bags) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_bags) return;
    for (int d = 0; d < dim; ++d) {
        float sum = 0.0f;
        for (int k = offsets[b]; k < offsets[b + 1]; ++k) sum += table[(long long)indices[k] * dim + d];
        out[(long long)b * dim + d] = sum;
    }
}

inline void launch_embedding_bag(const float* table, const int* indices, const int* offsets, float* out, int num_rows,
                                 int dim, int num_bags, long long num_indices, cudaStream_t stream) {
    (void)num_rows;
    (void)num_indices;
    embedding_bag_kernel<<<(num_bags + 255) / 256, 256, 0, stream>>>(table, indices, offsets, out, dim, num_bags);
}
