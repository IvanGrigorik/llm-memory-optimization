// Fused single-pass RMSNorm with 128-bit (float4) global loads and stores.
// Four threads cooperate on one group of 4 consecutive inner positions: thread q owns
// features [16q,16q+16), stages 16 float4 (64 regs), and the four partial sums are
// combined with two __shfl_xor_sync rounds. Input is read once, output written once.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

#define RMSNORM_FMAX 64
#define RMSNORM_QF   16   /* features per cooperating thread (64 / 4) */
#define RMSNORM_TPB  256

// Main kernel (selected by this name). Requires features == 64 and inner % 4 == 0.
// gridDim.y = batch, gridDim.x covers inner; threadIdx.x walks inner -> coalesced 16 B accesses.
__global__ __launch_bounds__(RMSNORM_TPB, 2) void rmsnorm_kernel(const float* __restrict__ input,
                                                                float* __restrict__ output,
                                                                int features, long long inner,
                                                                float eps) {
    const int q = threadIdx.x & 3;   // feature quarter owned by this thread
    const int g = threadIdx.x >> 2;  // position group inside the block
    const long long posRaw = (long long)blockIdx.x * RMSNORM_TPB + (long long)g * 4;
    const bool valid = posRaw < inner;
    // Clamp out-of-range groups onto the last valid group so every lane stays active
    // for the shuffles (their stores are predicated off).
    const long long pos = valid ? posRaw : (inner - 4);
    const long long base = (long long)blockIdx.y * RMSNORM_FMAX * inner + pos
                         + (long long)(q * RMSNORM_QF) * inner;
    const float* src = input + base;
    float* dst = output + base;

    float4 v[RMSNORM_QF];
#pragma unroll
    for (int f = 0; f < RMSNORM_QF; ++f)
        v[f] = __ldg(reinterpret_cast<const float4*>(src + (long long)f * inner));

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int f = 0; f < RMSNORM_QF; ++f) {
        s0 = fmaf(v[f].x, v[f].x, s0);
        s1 = fmaf(v[f].y, v[f].y, s1);
        s2 = fmaf(v[f].z, v[f].z, s2);
        s3 = fmaf(v[f].w, v[f].w, s3);
    }
    // combine the four feature quarters held by threads 4g..4g+3 (same warp)
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
    s3 += __shfl_xor_sync(0xffffffffu, s3, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
    s3 += __shfl_xor_sync(0xffffffffu, s3, 2);

    const float inv = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float)features + eps);
    if (valid) {
#pragma unroll
        for (int f = 0; f < RMSNORM_QF; ++f) {
            float4 o;
            o.x = v[f].x * inv;
            o.y = v[f].y * inv;
            o.z = v[f].z * inv;
            o.w = v[f].w * inv;
            *reinterpret_cast<float4*>(dst + (long long)f * inner) = o;
        }
    }
}

// Generic path (features != 64 or inner % 4 != 0): two passes over the row; the second hits L2.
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
    const int threads = RMSNORM_TPB;
    dim3 grid((unsigned)((inner + threads - 1) / threads), (unsigned)batch);
    if (features == RMSNORM_FMAX && (inner & 3) == 0 && inner >= 4)
        rmsnorm_kernel<<<grid, threads, 0, stream>>>(input, output, features, inner, eps);
    else
        rmsnorm_kernel_generic<<<grid, threads, 0, stream>>>(input, output, features, inner, eps);
}
