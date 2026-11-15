// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Optimized: 4 cells per thread along x with float4 (16 B) loads/stores, and a
// register sliding window over z so each input plane is fetched once per thread
// (3 planes alive) instead of 5 neighbour loads per cell. z is split across
// blockIdx.z so the grid keeps all SMs busy.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

#define HS_TX 32
#define HS_TY 8
#define HS_ZB 4

__device__ __forceinline__ float4 hs_ld4(const float* __restrict__ ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__global__ __launch_bounds__(HS_TX * HS_TY, 4) void hotspotOpt1(
        float* __restrict__ p, const float* __restrict__ tIn, float* __restrict__ tOut,
        float sdc, int nx, int ny, int nz,
        float ce, float cw,
        float cn, float cs,
        float ct, float cb,
        float cc)
{
    const float amb_temp = 80.0f;
    const float amb = ct * amb_temp;
    const int xy = nx * ny;

    // each thread owns 4 consecutive cells along x (one aligned float4) in one row j
    const int i = (blockIdx.x * HS_TX + threadIdx.x) * 4;
    const int j = blockIdx.y * HS_TY + threadIdx.y;
    if (i >= nx || j >= ny) return;

    const int k0 = blockIdx.z * HS_ZB;
    if (k0 >= nz) return;
    int k1 = k0 + HS_ZB;
    if (k1 > nz) k1 = nz;

    if (i + 4 > nx) {
        // scalar tail (never taken for nx divisible by 4): plain per-cell form
        for (int k = k0; k < k1; ++k) {
            for (int ii = i; ii < nx && ii < i + 4; ++ii) {
                int c = ii + j * nx + k * xy;
                int W = (ii == 0) ? c : c - 1;
                int E = (ii == nx - 1) ? c : c + 1;
                int N = (j == 0) ? c : c - nx;
                int S = (j == ny - 1) ? c : c + nx;
                int B = (k == 0) ? c : c - xy;
                int T = (k == nz - 1) ? c : c + xy;
                tOut[c] = cc * tIn[c] + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
                        + cn * tIn[N] + cb * tIn[B] + ct * tIn[T] + sdc * p[c] + amb;
            }
        }
        return;
    }

    // boundary-clamped neighbour positions (clamp = read own cell)
    const int xw = (i == 0) ? i : i - 1;
    const int xe = (i + 4 >= nx) ? (nx - 1) : (i + 4);
    const int yn = (j == 0) ? j : j - 1;
    const int ys = (j == ny - 1) ? j : j + 1;

    const int base = i + j * nx + k0 * xy;
    const int offC = base;                 // centre row  (i   .. i+3, row j  )
    const int offN = offC - j * nx + yn * nx;  // north row
    const int offS = offC - j * nx + ys * nx;  // south row
    const int offL = offC - i + xw;            // west neighbour of cell i
    const int offR = offC - i + xe;            // east neighbour of cell i+3

    float4 cA = hs_ld4(tIn + offC);
    float4 cN = hs_ld4(tIn + offN);
    float4 cS = hs_ld4(tIn + offS);
    float  cL = tIn[offL];
    float  cR = tIn[offR];

    float4 pA;                              // previous plane centre row (cb term)
    if (k0 == 0) pA = cA;
    else         pA = hs_ld4(tIn + offC - xy);

    for (int k = k0; k < k1; ++k) {
        const int kn = (k + 1 < nz) ? (k + 1) : k;
        float4 nA, nN, nS;
        float  nL, nR;
        if (kn != k) {                      // uniform branch over the block
            const int d = (kn - k) * xy;
            nA = hs_ld4(tIn + offC + d);
            nN = hs_ld4(tIn + offN + d);
            nS = hs_ld4(tIn + offS + d);
            nL = tIn[offL + d];
            nR = tIn[offR + d];
        } else {                            // z = nz-1: top clamps to own cell
            nA = cA; nN = cN; nS = cS; nL = cL; nR = cR;
        }
        const int o = (k - k0) * xy;
        const float4 pw = hs_ld4(p + offC + o);

        float4 r;
        r.x = cc * cA.x + cw * cL   + ce * cA.y + cs * cS.x + cn * cN.x + cb * pA.x + ct * nA.x + sdc * pw.x + amb;
        r.y = cc * cA.y + cw * cA.x + ce * cA.z + cs * cS.y + cn * cN.y + cb * pA.y + ct * nA.y + sdc * pw.y + amb;
        r.z = cc * cA.z + cw * cA.y + ce * cA.w + cs * cS.z + cn * cN.z + cb * pA.z + ct * nA.z + sdc * pw.z + amb;
        r.w = cc * cA.w + cw * cA.z + ce * cR   + cs * cS.w + cn * cN.w + cb * pA.w + ct * nA.w + sdc * pw.w + amb;

        *reinterpret_cast<float4*>(tOut + offC + o) = r;

        pA = cA; cA = nA; cN = nN; cS = nS; cL = nL; cR = nR;
    }
    return;
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferL1);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));
    const dim3 block(HS_TX, HS_TY, 1);
    const int gx = ((nx + 3) / 4 + HS_TX - 1) / HS_TX;
    const int gy = (ny + HS_TY - 1) / HS_TY;
    const int gz = (nz + HS_ZB - 1) / HS_ZB;
    const dim3 grid(gx, gy, gz);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
