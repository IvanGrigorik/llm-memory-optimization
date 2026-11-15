// Fused single-pass RMSNorm: 16 B (float4) coalesced global loads/stores staged through
// shared memory with cp.async. A block owns 128 consecutive inner positions (a 128-float
// chunk of each of the 64 feature rows); warp w copies rows 16w..16w+15, lane l copies
// positions 4l..4l+3, so every warp instruction moves 512 B contiguous inside ONE row.
// The per-position sum of squares uses a conflict-free transposed shared read, then the
// tile is scaled in place and streamed back out with plain 128-bit stores.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

#define RMSNORM_FMAX   64
#define RMSNORM_TPB    128                            /* threads per block */
#define RMSNORM_PPB    128                            /* positions per block */
#define RMSNORM_WARPS  4
#define RMSNORM_RPW    (RMSNORM_FMAX / RMSNORM_WARPS) /* 16 feature rows per warp */

__device__ __forceinline__ void rms_cp_async16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

// Main kernel (selected by this name). Requires features == 64 and inner % 4 == 0.
// gridDim.y = batch, gridDim.x covers inner; lane walks inner -> coalesced 16 B accesses.
__global__ __launch_bounds__(RMSNORM_TPB, 3) void rmsnorm_kernel(const float* __restrict__ input,
                                                                float* __restrict__ output,
                                                                int features, long long inner,
                                                                float eps) {
    __shared__ float tile[RMSNORM_FMAX][RMSNORM_PPB];   /* 32 KB */

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long p0 = (long long)blockIdx.x * RMSNORM_PPB;
    const long long left = inner - p0;
    const int rem = (int)(left < (long long)RMSNORM_PPB ? left : (long long)RMSNORM_PPB);
    const long long base = (long long)blockIdx.y * (RMSNORM_FMAX * inner) + p0;
    const float* src = input + base;
    float* dst = output + base;

    const int col = lane * 4;          /* this lane's 4 positions inside the tile */
    const bool cok = (col < rem);      /* rem % 4 == 0, so a 16 B chunk is all-in or all-out */

    /* ---- load phase: async 16 B copies, all 16 issued before the single wait ---- */
    if (rem == RMSNORM_PPB) {
#pragma unroll
        for (int r = 0; r < RMSNORM_RPW; ++r) {
            const int f = warp * RMSNORM_RPW + r;
            rms_cp_async16(&tile[f][col], src + (long long)f * inner + col);
        }
    } else {
#pragma unroll
        for (int r = 0; r < RMSNORM_RPW; ++r) {
            const int f = warp * RMSNORM_RPW + r;
            if (cok) rms_cp_async16(&tile[f][col], src + (long long)f * inner + col);
        }
    }
    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    /* ---- per-position sum of squares: thread tid owns position tid (conflict free) ---- */
    if (tid < rem) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
        for (int f = 0; f < RMSNORM_FMAX; f += 4) {
            const float a0 = tile[f][tid];
            const float a1 = tile[f + 1][tid];
            const float a2 = tile[f + 2][tid];
            const float a3 = tile[f + 3][tid];
            s0 = fmaf(a0, a0, s0);
            s1 = fmaf(a1, a1, s1);
            s2 = fmaf(a2, a2, s2);
            s3 = fmaf(a3, a3, s3);
        }
        const float inv = 1.0f / sqrtf((s0 + s1 + s2 + s3) * (1.0f / (float)features) + eps);
#pragma unroll
        for (int f = 0; f < RMSNORM_FMAX; ++f) tile[f][tid] *= inv;
    }
    __syncthreads();

    /* ---- store phase: same mapping as the load, 512 B per warp instruction ---- */
    if (rem == RMSNORM_PPB) {
#pragma unroll
        for (int r = 0; r < RMSNORM_RPW; ++r) {
            const int f = warp * RMSNORM_RPW + r;
            const float4 v = *reinterpret_cast<const float4*>(&tile[f][col]);
            *reinterpret_cast<float4*>(dst + (long long)f * inner + col) = v;
        }
    } else {
#pragma unroll
        for (int r = 0; r < RMSNORM_RPW; ++r) {
            const int f = warp * RMSNORM_RPW + r;
            if (cok) {
                const float4 v = *reinterpret_cast<const float4*>(&tile[f][col]);
                *reinterpret_cast<float4*>(dst + (long long)f * inner + col) = v;
            }
        }
    }
}

// Generic path (features != 64 or inner % 4 != 0): two passes over the row; second hits L2.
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
