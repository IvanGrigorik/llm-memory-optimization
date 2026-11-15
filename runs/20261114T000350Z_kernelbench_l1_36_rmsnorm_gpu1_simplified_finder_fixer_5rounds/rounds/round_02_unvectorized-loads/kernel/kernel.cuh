// Fused single-pass RMSNorm with 64-bit (float2) vectorized global loads and stores.
// Each thread owns two consecutive inner positions and stages its whole 64-feature row
// in registers (128 value regs), so the input is read once and the output written once.
// Each position keeps its OWN sum of squares / inverse RMS (the previous attempts wrongly
// divided by the mean over both positions).
#pragma once
#include <cuda_runtime.h>
#include <cmath>

#define RMSNORM_FMAX 64
#define RMSNORM_TPB  128   /* threads per block on the vectorized path */
#define RMSNORM_PPB  256   /* positions per block = 2 * TPB */

// Main kernel (selected by this name). Requires features == 64 and inner even.
// gridDim.y = batch, gridDim.x covers inner; threadIdx.x walks inner -> coalesced 8 B accesses.
__global__ __launch_bounds__(RMSNORM_TPB, 3) void rmsnorm_kernel(const float* __restrict__ input,
                                                                float* __restrict__ output,
                                                                int features, long long inner,
                                                                float eps) {
    const long long pos = (long long)blockIdx.x * RMSNORM_PPB + (long long)threadIdx.x * 2;
    if (pos >= inner) return;  /* inner is even here, so a thread never straddles the end */
    const long long base = (long long)blockIdx.y * RMSNORM_FMAX * inner + pos;
    const float* src = input + base;
    float* dst = output + base;

    float2 v[RMSNORM_FMAX];
#pragma unroll
    for (int f = 0; f < RMSNORM_FMAX; ++f)
        v[f] = __ldg(reinterpret_cast<const float2*>(src + (long long)f * inner));

    float s0 = 0.0f, s1 = 0.0f;   /* squares for position pos and pos+1 */
#pragma unroll
    for (int f = 0; f < RMSNORM_FMAX; ++f) {
        s0 = fmaf(v[f].x, v[f].x, s0);
        s1 = fmaf(v[f].y, v[f].y, s1);
    }
    const float invf = 1.0f / (float)features;
    const float inv0 = 1.0f / sqrtf(s0 * invf + eps);   /* per-position RMS */
    const float inv1 = 1.0f / sqrtf(s1 * invf + eps);
#pragma unroll
    for (int f = 0; f < RMSNORM_FMAX; ++f) {
        float2 o;
        o.x = v[f].x * inv0;
        o.y = v[f].y * inv1;
        *reinterpret_cast<float2*>(dst + (long long)f * inner) = o;
    }
}

// Generic path (features != 64 or odd inner): two passes over the row; the second hits L2.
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
    if (features == RMSNORM_FMAX && (inner & 1) == 0) {
        dim3 grid((unsigned)((inner + RMSNORM_PPB - 1) / RMSNORM_PPB), (unsigned)batch);
        rmsnorm_kernel<<<grid, RMSNORM_TPB, 0, stream>>>(input, output, features, inner, eps);
    } else {
        const int threads = 256;
        dim3 grid((unsigned)((inner + threads - 1) / threads), (unsigned)batch);
        rmsnorm_kernel_generic<<<grid, threads, 0, stream>>>(input, output, features, inner, eps);
    }
}
