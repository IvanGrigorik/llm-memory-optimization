// Single fused RMSNorm: round 0 ran two kernels (stats -> 117 MB inverse-RMS buffer, then
// normalize) and read the 7.5 GiB input twice. Here one kernel stages each position's whole
// 64-feature row in registers, so the input is read once and the output written once.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

#define RMSNORM_FMAX 64

// Main kernel (selected by this name). Requires features == RMSNORM_FMAX.
// gridDim.y = batch, gridDim.x covers inner; threadIdx.x walks inner -> coalesced accesses.
__global__ __launch_bounds__(256, 2) void rmsnorm_kernel(const float* __restrict__ input,
                                                        float* __restrict__ output,
                                                        int features, long long inner,
                                                        float eps) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inner) return;
    const long long base = (long long)blockIdx.y * RMSNORM_FMAX * inner + i;
    const float* src = input + base;
    float* dst = output + base;
    float v[RMSNORM_FMAX];
    const float* p = src;
#pragma unroll
    for (int f = 0; f < RMSNORM_FMAX; ++f, p += inner) v[f] = p[0];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int f = 0; f < RMSNORM_FMAX; f += 4) {
        s0 += v[f] * v[f];
        s1 += v[f + 1] * v[f + 1];
        s2 += v[f + 2] * v[f + 2];
        s3 += v[f + 3] * v[f + 3];
    }
    const float inv = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float)features + eps);
    float* q = dst;
#pragma unroll
    for (int f = 0; f < RMSNORM_FMAX; ++f, q += inner) q[0] = v[f] * inv;
}

// Generic path (features != RMSNORM_FMAX): two passes over the row; the second hits L2.
__global__ void rmsnorm_kernel_generic(const float* __restrict__ input,
                                       float* __restrict__ output, int features,
                                       long long inner, float eps) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inner) return;
    const long long step = inner;
    const long long base = (long long)blockIdx.y * (long long)features * inner + i;
    const float* src = input + base;
    float* dst = output + base;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const float* p = src;
    int f = 0;
    for (; f + 4 <= features; f += 4, p += 4 * step) {
        const float a0 = p[0];
        const float a1 = p[step];
        const float a2 = p[2 * step];
        const float a3 = p[3 * step];
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
    }
    for (; f < features; ++f, p += step) {
        const float a = p[0];
        s0 += a * a;
    }
    const float inv = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float)features + eps);
    p = src;
    float* q = dst;
    f = 0;
    for (; f + 4 <= features; f += 4, p += 4 * step, q += 4 * step) {
        q[0] = p[0] * inv;
        q[step] = p[step] * inv;
        q[2 * step] = p[2 * step] * inv;
        q[3 * step] = p[3 * step] * inv;
    }
    for (; f < features; ++f, p += step, q += step) q[0] = p[0] * inv;
}

inline void launch_rmsnorm(const float* input, float* output, int batch, int features,
                           long long inner, float eps, cudaStream_t stream) {
    if (batch <= 0 || features <= 0 || inner <= 0) return;
    const int threads = 256;
    dim3 grid((unsigned)((inner + threads - 1) / threads), (unsigned)batch);
    if (features == RMSNORM_FMAX)
        rmsnorm_kernel<<<grid, threads, 0, stream>>>(input, output, features, inner, eps);
    else
        rmsnorm_kernel_generic<<<grid, threads, 0, stream>>>(input, output, features, inner, eps);
}
