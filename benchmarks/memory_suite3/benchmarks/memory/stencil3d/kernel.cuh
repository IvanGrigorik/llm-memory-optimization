// Baseline multi-step 3D 7-point Jacobi stencil. Only this file is editable.
#pragma once
#include <cuda_runtime.h>

// One sweep per launch, one thread per cell. Every sweep reads the whole grid from DRAM and writes it back, and each
// cell's six neighbours are fetched straight from global memory with no reuse across threads.
__global__ void stencil3d_kernel(const float* __restrict__ u, float* __restrict__ v, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    const long long sy = nx, sz = (long long)nx * ny;
    const long long p = i + j * sy + k * sz;
    if (i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1) { v[p] = u[p]; return; }
    v[p] = 0.5f * u[p] + (u[p - 1] + u[p + 1] + u[p - sy] + u[p + sy] + u[p - sz] + u[p + sz]) * (1.0f / 12.0f);
}

inline void launch_stencil3d(const float* in, float* out, float* scratch, int nx, int ny, int nz, int steps,
                             cudaStream_t stream) {
    const size_t bytes = size_t(nx) * ny * nz * sizeof(float);
    if (steps == 0) { cudaMemcpyAsync(out, in, bytes, cudaMemcpyDeviceToDevice, stream); return; }
    const dim3 block(32, 8, 1), grid((nx + 31) / 32, (ny + 7) / 8, nz);
    const float* src = in;
    for (int t = 0; t < steps; ++t) {
        float* dst = ((steps - 1 - t) % 2 == 0) ? out : scratch;  // the last sweep always writes out
        stencil3d_kernel<<<grid, block, 0, stream>>>(src, dst, nx, ny, nz);
        src = dst;
    }
}
