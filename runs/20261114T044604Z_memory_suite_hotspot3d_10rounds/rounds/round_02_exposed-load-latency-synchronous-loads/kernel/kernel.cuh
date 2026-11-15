// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Round 2: same 4-cells-per-thread / float4 layout and register z-window as round 1,
// but the exposed load latency is attacked: inputs are const __restrict__ so ptxas may
// hoist loads above the output stores, the top-plane index is clamped branchlessly so
// every load is unconditional, and the k loop is unrolled 4x so four planes worth of
// independent float4 loads are in flight per thread.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

__device__ __forceinline__ float4 hs_ld4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void hs_st4(float* ptr, const float4& v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

// reference-form scalar cell, used only for odd nx / unaligned base / tail cells
__device__ __forceinline__ void hs_cell(const float* tIn, const float* p, float* tOut,
        int ii, int j, int k, int nx, int ny, int nz, int xy,
        float sdc, float ce, float cw, float cn, float cs, float ct, float cb, float cc)
{
    const float amb_temp = 80.0f;
    const int c = ii + j * nx + k * xy;
    const int W = (ii == 0) ? c : c - 1;
    const int E = (ii == nx - 1) ? c : c + 1;
    const int N = (j == 0) ? c : c - nx;
    const int S = (j == ny - 1) ? c : c + nx;
    const int B = (k == 0) ? c : c - xy;
    const int T = (k == nz - 1) ? c : c + xy;
    tOut[c] = cc * tIn[c] + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
            + cn * tIn[N] + cb * tIn[B] + ct * tIn[T] + sdc * p[c] + ct * amb_temp;
}

__global__ void __launch_bounds__(256, 2)
hotspotOpt1(const float* __restrict__ p, const float* __restrict__ tIn,
        float* __restrict__ tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw,
        float cn, float cs,
        float ct, float cb,
        float cc)
{
    const float amb_temp = 80.0f;
    const int xy = nx * ny;
    const int GX = (nx + 3) >> 2;                 // groups of 4 cells along x
    const int xg_stride = gridDim.x * blockDim.x;
    const int j_stride = gridDim.y * blockDim.y;
    const int xg0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    const bool vec = ((nx & 3) == 0) &&
                     (((reinterpret_cast<unsigned long long>(tIn) |
                        reinterpret_cast<unsigned long long>(tOut) |
                        reinterpret_cast<unsigned long long>(p)) & 15ULL) == 0ULL);

    if (!vec) {
        for (int j = j0; j < ny; j += j_stride)
            for (int xg = xg0; xg < GX; xg += xg_stride)
                for (int ii = xg * 4; ii < nx && ii < xg * 4 + 4; ++ii)
                    for (int k = 0; k < nz; ++k)
                        hs_cell(tIn, p, tOut, ii, j, k, nx, ny, nz, xy,
                                sdc, ce, cw, cn, cs, ct, cb, cc);
        return;
    }

    for (int j = j0; j < ny; j += j_stride) {
        const int yn = (j == 0) ? j : j - 1;
        const int ys = (j == ny - 1) ? j : j + 1;
        const int baseC = j * nx;
        const int baseN = yn * nx;
        const int baseS = ys * nx;
        for (int xg = xg0; xg < GX; xg += xg_stride) {
            const int i = xg * 4;
            if (i + 4 > nx) {                       // partial group (odd nx only)
                for (int ii = i; ii < nx; ++ii)
                    for (int k = 0; k < nz; ++k)
                        hs_cell(tIn, p, tOut, ii, j, k, nx, ny, nz, xy,
                                sdc, ce, cw, cn, cs, ct, cb, cc);
                continue;
            }
            const int xw = (i == 0) ? i : i - 1;
            const int xe = (i + 4 >= nx) ? (nx - 1) : (i + 4);
            const int offC = i + baseC;
            const int offN = i + baseN;
            const int offS = i + baseS;
            const int offL = xw + baseC;
            const int offR = xe + baseC;

            float4 prev = hs_ld4(tIn + offC);       // plane 0 centre row
            float4 cur = prev;
            // 4x unroll: the four planes' north/south/power/top loads are independent
            // (restrict pointers), so they are all issued before the first compute.
#pragma unroll 4
            for (int k = 0; k < nz; ++k) {
                const int off = k * xy;
                const int kt = (k + 1 < nz) ? (k + 1) : k;   // branchless top clamp
                const float4 next = hs_ld4(tIn + offC + kt * xy);
                const float4 cN = hs_ld4(tIn + offN + off);
                const float4 cS = hs_ld4(tIn + offS + off);
                const float4 pw = hs_ld4(p + offC + off);
                const float cL = tIn[offL + off];
                const float cR = tIn[offR + off];

                float4 r;
                r.x = cc * cur.x + cw * cL   + ce * cur.y + cs * cS.x + cn * cN.x + cb * prev.x + ct * next.x + sdc * pw.x + ct * amb_temp;
                r.y = cc * cur.y + cw * cur.x + ce * cur.z + cs * cS.y + cn * cN.y + cb * prev.y + ct * next.y + sdc * pw.y + ct * amb_temp;
                r.z = cc * cur.z + cw * cur.y + ce * cur.w + cs * cS.z + cn * cN.z + cb * prev.z + ct * next.z + sdc * pw.z + ct * amb_temp;
                r.w = cc * cur.w + cw * cur.z + ce * cR   + cs * cS.w + cn * cN.w + cb * prev.w + ct * next.w + sdc * pw.w + ct * amb_temp;

                hs_st4(tOut + offC + off, r);
                prev = cur;
                cur = next;
            }
        }
    }
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferL1);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));
    const dim3 block(32, 8, 1);
    const int gx = ((nx + 3) / 4 + 31) / 32;
    const int gy = (ny + 7) / 8;
    const dim3 grid(gx, gy, 1);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
