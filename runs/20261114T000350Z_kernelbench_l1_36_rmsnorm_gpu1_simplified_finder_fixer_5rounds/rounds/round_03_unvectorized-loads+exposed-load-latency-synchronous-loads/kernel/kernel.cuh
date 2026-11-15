// Fused single-pass RMSNorm with 16 B (float4) per-thread global accesses.
// A group of 4 lanes owns 4 consecutive inner positions and splits the 64 features
// 16-per-lane, so a thread stages only 16 float4 (64 value regs) and the per-position
// sum of squares is finished with a 2-step butterfly shuffle inside the 4-lane group.
// All 16 loads are issued back-to-back before first use (ILP hides load latency), then
// the 16 stores stream out with __stcs. 16 B/thread = 512 B per warp instruction = 16 sectors.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

#define RMSNORM_FMAX  64
#define RMSNORM_TPB   128   /* threads per block on the vectorized path */
#define RMSNORM_LANES 4     /* lanes cooperating on one 4-position group */
#define RMSNORM_FPT   (RMSNORM_FMAX / RMSNORM_LANES)  /* 16 features per thread */
#define RMSNORM_PPB   RMSNORM_TPB                     /* 4 pos/group, TPB/4 groups */

// Main kernel (selected by this name). Requires features == 64 and inner % 4 == 0.
// gridDim.y = batch, gridDim.x covers inner; consecutive lanes walk inner -> coalesced.
__global__ __launch_bounds__(RMSNORM_TPB, 4) void rmsnorm_kernel(const float* __restrict__ input,
                                                                float* __restrict__ output,
                                                                int features, long long inner,
                                                                float eps) {
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)(threadIdx.x >> 5);
    const int g = lane >> 2;   /* 4-position group inside the warp */
    const int q = lane & 3;    /* feature quarter owned by this lane */

    const long long pos = (long long)blockIdx.x * RMSNORM_PPB + (long long)(warp * 32 + g * 4);
    const bool act = (pos < inner);
    /* inner % 4 == 0, so groups never straddle the end; inactive groups keep every lane
       in the shuffle by reading a valid (already owned) group and skipping the store. */
    const long long p0 = act ? pos : (inner - 4);
    const long long base = (long long)blockIdx.y * (RMSNORM_FMAX * inner) + p0 +
                           (long long)(q * RMSNORM_FPT) * inner;
    const float* src = input + base;
    float* dst = output + base;

    float4 v[RMSNORM_FPT];
#pragma unroll
    for (int j = 0; j < RMSNORM_FPT; ++j)
        v[j] = __ldg(reinterpret_cast<const float4*>(src + (long long)j * inner));

    /* one accumulator per position (x,y,z,w = pos..pos+3), two chains each */
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
    for (int j = 0; j < RMSNORM_FPT; j += 2) {
        s0 = fmaf(v[j].x, v[j].x, s0);
        s1 = fmaf(v[j].y, v[j].y, s1);
        s2 = fmaf(v[j].z, v[j].z, s2);
        s3 = fmaf(v[j].w, v[j].w, s3);
        t0 = fmaf(v[j + 1].x, v[j + 1].x, t0);
        t1 = fmaf(v[j + 1].y, v[j + 1].y, t1);
        t2 = fmaf(v[j + 1].z, v[j + 1].z, t2);
        t3 = fmaf(v[j + 1].w, v[j + 1].w, t3);
    }
    s0 += t0; s1 += t1; s2 += t2; s3 += t3;
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
    s3 += __shfl_xor_sync(0xffffffffu, s3, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
    s3 += __shfl_xor_sync(0xffffffffu, s3, 2);

    const float invf = 1.0f / (float)features;
    float4 inv;
    inv.x = 1.0f / sqrtf(s0 * invf + eps);   /* per-position inverse RMS */
    inv.y = 1.0f / sqrtf(s1 * invf + eps);
    inv.z = 1.0f / sqrtf(s2 * invf + eps);
    inv.w = 1.0f / sqrtf(s3 * invf + eps);

    if (act) {
#pragma unroll
        for (int j = 0; j < RMSNORM_FPT; ++j) {
            float4 o;
            o.x = v[j].x * inv.x;
            o.y = v[j].y * inv.y;
            o.z = v[j].z * inv.z;
            o.w = v[j].w * inv.w;
            __stcs(reinterpret_cast<float4*>(dst + (long long)j * inner), o);
        }
    }
}

// Generic path (features != 64 or inner not a multiple of 4): two passes over the row;
// the second hits L2. Unchanged.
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
    if (features == RMSNORM_FMAX && (inner & 3) == 0) {
        dim3 grid((unsigned)((inner + RMSNORM_PPB - 1) / RMSNORM_PPB), (unsigned)batch);
        rmsnorm_kernel<<<grid, RMSNORM_TPB, 0, stream>>>(input, output, features, inner, eps);
    } else {
        const int threads = 256;
        dim3 grid((unsigned)((inner + threads - 1) / threads), (unsigned)batch);
        rmsnorm_kernel_generic<<<grid, threads, 0, stream>>>(input, output, features, inner, eps);
    }
}
