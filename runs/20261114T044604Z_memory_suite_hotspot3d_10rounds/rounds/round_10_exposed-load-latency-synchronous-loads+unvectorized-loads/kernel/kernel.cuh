// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Round 10 (Exposed load latency + Unvectorized loads, on round 8): every global load in the
// hot path is a 16 B float4 and every load that plane k consumes is issued at least one
// iteration earlier. The west/east halo columns are prefetched one plane ahead with
// predicated float4 loads on lanes 0/31 (round 8 issued a scalar load and consumed it in the
// same iteration), and the centre row of plane k+2 uses a branchless clamped index, so the
// loop body keeps no load->use dependency. Unroll raised to 4 so four planes of prefetches
// stay in flight. Geometry, arithmetic order and clamps are round 8's.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

__device__ __forceinline__ float4 hs_ld4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void hs_st4(float* ptr, const float4& v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

// identical arithmetic order to the reference cell, four cells at a time
__device__ __forceinline__ void hs_apply(float4& r, const float4& cur, const float4& prev,
        const float4& nxt, const float4& cN, const float4& cS, const float4& pw,
        float wv, float ev,
        float sdc, float ce, float cw, float cn, float cs, float ct, float cb, float cc,
        float amb_temp)
{
    r.x = cc * cur.x + cw * wv    + ce * cur.y + cs * cS.x + cn * cN.x + cb * prev.x + ct * nxt.x + sdc * pw.x + ct * amb_temp;
    r.y = cc * cur.y + cw * cur.x + ce * cur.z + cs * cS.y + cn * cN.y + cb * prev.y + ct * nxt.y + sdc * pw.y + ct * amb_temp;
    r.z = cc * cur.z + cw * cur.y + ce * cur.w + cs * cS.z + cn * cN.z + cb * prev.z + ct * nxt.z + sdc * pw.z + ct * amb_temp;
    r.w = cc * cur.w + cw * cur.z + ce * ev    + cs * cS.w + cn * cN.w + cb * prev.w + ct * nxt.w + sdc * pw.w + ct * amb_temp;
}

// reference-form scalar cell: odd nx / unaligned base / partial column groups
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

    // shuffle path needs every lane active with 4 adjacent columns of one row:
    // 32 threads per block row, exact one-shot coverage, no partial groups
    const bool wfast = ((int)blockDim.x == 32) && ((nx & 127) == 0) &&
                       (GX == xg_stride) &&
                       (ny == (int)(gridDim.y * blockDim.y));

    if (wfast) {
        const int i = xg0 << 2;                   // 4 columns per thread
        const int j = j0;
        const int yn = (j == 0) ? j : j - 1;
        const int ys = (j == ny - 1) ? j : j + 1;
        const int offC = i + j * nx;
        const int offN = i + yn * nx;
        const int offS = i + ys * nx;
        const bool atW = (i == 0);
        const bool atE = (i + 4 >= nx);
        const bool l0  = (threadIdx.x == 0);
        const bool l31 = (threadIdx.x == 31);
        const int klast = nz - 1;

        // register window: prev = plane k-1, cur = plane k, nxt = plane k+1
        const float4 c0 = hs_ld4(tIn + offC);
        const float4 c1 = (klast > 0) ? hs_ld4(tIn + offC + xy) : c0;
        float4 prev = c0, cur = c0, nxt = c1;
        float4 nN = hs_ld4(tIn + offN);           // plane 0 neighbours, prefetched
        float4 nS = hs_ld4(tIn + offS);
        float4 nP = hs_ld4(p + offC);
        // halo columns of plane 0: 16 B aligned float4 loads, one lane active each
        float hw = (l0 && !atW) ? hs_ld4(tIn + offC - 4).w : 0.0f;
        float he = (l31 && !atE) ? hs_ld4(tIn + offC + 4).x : 0.0f;

        int off = 0;
#pragma unroll 4
        for (int k = 0; k < klast; ++k) {
            const int off1 = off + xy;
            const int kc = (k + 2 <= klast) ? (k + 2) : klast;   // branchless clamp

            // consume what earlier iterations prefetched
            float wv = __shfl_up_sync(0xffffffffu, cur.w, 1);
            float ev = __shfl_down_sync(0xffffffffu, cur.x, 1);
            if (l0)  wv = atW ? cur.x : hw;
            if (l31) ev = atE ? cur.w : he;
            const float4 cN = nN, cS = nS, pw = nP;

            // issue everything plane k+1 needs before computing plane k
            nN = hs_ld4(tIn + offN + off1);
            nS = hs_ld4(tIn + offS + off1);
            nP = hs_ld4(p + offC + off1);
            const float4 c2 = hs_ld4(tIn + offC + kc * xy);      // centre of plane k+2
            hw = (l0 && !atW) ? hs_ld4(tIn + offC + off1 - 4).w : 0.0f;
            he = (l31 && !atE) ? hs_ld4(tIn + offC + off1 + 4).x : 0.0f;

            float4 r;
            hs_apply(r, cur, prev, nxt, cN, cS, pw, wv, ev,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_st4(tOut + offC + off, r);
            prev = cur;
            cur = nxt;
            nxt = c2;
            off = off1;
        }
        {   // top plane: its top neighbour clamps to itself, no reload needed
            float wv = __shfl_up_sync(0xffffffffu, cur.w, 1);
            float ev = __shfl_down_sync(0xffffffffu, cur.x, 1);
            if (l0)  wv = atW ? cur.x : hw;
            if (l31) ev = atE ? cur.w : he;

            float4 r;
            hs_apply(r, cur, prev, cur, nN, nS, nP, wv, ev,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_st4(tOut + offC + off, r);
        }
        return;
    }

    // generic vector path: same layout, halo columns fetched with scalar global loads
    for (int j = j0; j < ny; j += j_stride) {
        const int yn = (j == 0) ? j : j - 1;
        const int ys = (j == ny - 1) ? j : j + 1;
        const int baseC = j * nx;
        const int baseN = yn * nx;
        const int baseS = ys * nx;
        for (int xg = xg0; xg < GX; xg += xg_stride) {
            const int i = xg * 4;
            if (i + 4 > nx) {                     // partial group (odd nx only)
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

            float4 prev = hs_ld4(tIn + offC);
            float4 cur = prev;
#pragma unroll 2
            for (int k = 0; k < nz; ++k) {
                const int off = k * xy;
                const int kt = (k + 1 < nz) ? (k + 1) : k;   // branchless top clamp
                const float4 nxt = hs_ld4(tIn + offC + kt * xy);
                const float4 cN = hs_ld4(tIn + offN + off);
                const float4 cS = hs_ld4(tIn + offS + off);
                const float4 pw = hs_ld4(p + offC + off);
                const float cL = tIn[offL + off];
                const float cR = tIn[offR + off];

                float4 r;
                hs_apply(r, cur, prev, nxt, cN, cS, pw, cL, cR,
                         sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
                hs_st4(tOut + offC + off, r);
                prev = cur;
                cur = nxt;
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
