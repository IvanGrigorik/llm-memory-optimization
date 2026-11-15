// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Optimized: 4 cells per thread along x with float4 (16 B) loads/stores, plus a
// register sliding window over z so each input plane is fetched once per thread
// instead of 5 neighbour loads per cell. Work is enumerated with grid-stride
// loops over (x-group, row, z-chunk) so every cell is produced exactly once for
// any launch configuration (blockDim/gridDim are read from the kernel, not
// assumed), and the tuned launcher keeps all SMs busy in a single wave.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

#define HS_ZB 4

__device__ __forceinline__ float4 hs_ld4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void hs_st4(float* ptr, const float4& v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

// scalar per-cell column (generic path: nx not a multiple of 4, or unaligned base)
__device__ __forceinline__ void hs_cell_column(const float* tIn, const float* p, float* tOut,
        int ii, int j, int k0, int k1, int nx, int ny, int nz, int xy,
        float sdc, float ce, float cw, float cn, float cs, float ct, float cb,
        float cc, float amb)
{
    const int c0 = ii + j * nx + k0 * xy;
    const int W = (ii == 0) ? c0 : c0 - 1;
    const int E = (ii == nx - 1) ? c0 : c0 + 1;
    const int N = (j == 0) ? c0 : c0 - nx;
    const int S = (j == ny - 1) ? c0 : c0 + nx;
    for (int k = k0; k < k1; ++k) {
        const int d = (k - k0) * xy;
        const int B = (k == 0) ? (c0 + d) : (c0 + d - xy);
        const int T = (k == nz - 1) ? (c0 + d) : (c0 + d + xy);
        tOut[c0 + d] = cc * tIn[c0 + d] + cw * tIn[W + d] + ce * tIn[E + d]
                + cs * tIn[S + d] + cn * tIn[N + d] + cb * tIn[B] + ct * tIn[T]
                + sdc * p[c0 + d] + amb;
    }
}

__global__ __launch_bounds__(256, 4) void hotspotOpt1(float *p, float* tIn, float *tOut,
        float sdc, int nx, int ny, int nz,
        float ce, float cw,
        float cn, float cs,
        float ct, float cb,
        float cc)
{
    const float amb = ct * 80.0f;
    const int xy = nx * ny;
    const int GX = (nx + 3) >> 2;               // groups of 4 cells along x
    const int NK = (nz + HS_ZB - 1) / HS_ZB;    // z chunks
    const int xg_stride = gridDim.x * blockDim.x;
    const int j_stride = gridDim.y * blockDim.y;
    const int nk_stride = gridDim.z;
    const int xg0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    const bool vec = ((nx & 3) == 0) &&
                     ((((size_t)tIn | (size_t)tOut | (size_t)p) & 15) == 0);

    if (!vec) {
        for (int nk = blockIdx.z; nk < NK; nk += nk_stride) {
            const int k0 = nk * HS_ZB;
            int k1 = k0 + HS_ZB; if (k1 > nz) k1 = nz;
            for (int j = j0; j < ny; j += j_stride)
                for (int xg = xg0; xg < GX; xg += xg_stride)
                    for (int ii = xg * 4; ii < nx && ii < xg * 4 + 4; ++ii)
                        hs_cell_column(tIn, p, tOut, ii, j, k0, k1, nx, ny, nz, xy,
                                       sdc, ce, cw, cn, cs, ct, cb, cc, amb);
        }
        return;
    }

    for (int nk = blockIdx.z; nk < NK; nk += nk_stride) {
        const int k0 = nk * HS_ZB;
        if (k0 >= nz) continue;
        int k1 = k0 + HS_ZB; if (k1 > nz) k1 = nz;
        for (int j = j0; j < ny; j += j_stride) {
            const int yn = (j == 0) ? j : j - 1;
            const int ys = (j == ny - 1) ? j : j + 1;
            const int rowC = j * nx + k0 * xy;
            const int rowN = yn * nx + k0 * xy;
            const int rowS = ys * nx + k0 * xy;
            for (int xg = xg0; xg < GX; xg += xg_stride) {
                const int i = xg * 4;
                if (i + 4 > nx) {
                    for (int ii = i; ii < nx; ++ii)
                        hs_cell_column(tIn, p, tOut, ii, j, k0, k1, nx, ny, nz, xy,
                                       sdc, ce, cw, cn, cs, ct, cb, cc, amb);
                    continue;
                }
                const int xw = (i == 0) ? i : i - 1;
                const int xe = (i + 4 >= nx) ? (nx - 1) : (i + 4);
                const int offC = i + rowC;
                const int offN = i + rowN;
                const int offS = i + rowS;
                const int offL = xw + j * nx + k0 * xy;
                const int offR = xe + j * nx + k0 * xy;

                float4 cA = hs_ld4(tIn + offC);
                float4 cN = hs_ld4(tIn + offN);
                float4 cS = hs_ld4(tIn + offS);
                float  cL = tIn[offL];
                float  cR = tIn[offR];
                float4 pA = (k0 == 0) ? cA : hs_ld4(tIn + offC - xy);

                for (int k = k0; k < k1; ++k) {
                    const int kn = (k + 1 < nz) ? (k + 1) : k;
                    float4 nA, nN, nS;
                    float  nL, nR;
                    if (kn != k) {                  // uniform branch
                        const int d = (kn - k) * xy;
                        nA = hs_ld4(tIn + offC + d);
                        nN = hs_ld4(tIn + offN + d);
                        nS = hs_ld4(tIn + offS + d);
                        nL = tIn[offL + d];
                        nR = tIn[offR + d];
                    } else {                        // k == nz-1: top clamps to own cell
                        nA = cA; nN = cN; nS = cS; nL = cL; nR = cR;
                    }
                    const int o = (k - k0) * xy;
                    const float4 pw = hs_ld4(p + offC + o);

                    float4 r;
                    r.x = cc * cA.x + cw * cL   + ce * cA.y + cs * cS.x + cn * cN.x + cb * pA.x + ct * nA.x + sdc * pw.x + amb;
                    r.y = cc * cA.y + cw * cA.x + ce * cA.z + cs * cS.y + cn * cN.y + cb * pA.y + ct * nA.y + sdc * pw.y + amb;
                    r.z = cc * cA.z + cw * cA.y + ce * cA.w + cs * cS.z + cn * cN.z + cb * pA.z + ct * nA.z + sdc * pw.z + amb;
                    r.w = cc * cA.w + cw * cA.z + ce * cR   + cs * cS.w + cn * cN.w + cb * pA.w + ct * nA.w + sdc * pw.w + amb;

                    hs_st4(tOut + offC + o, r);

                    pA = cA; cA = nA; cN = nN; cS = nS; cL = nL; cR = nR;
                }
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
    const int gz = (nz + HS_ZB - 1) / HS_ZB;
    const dim3 grid(gx, gy, gz);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
