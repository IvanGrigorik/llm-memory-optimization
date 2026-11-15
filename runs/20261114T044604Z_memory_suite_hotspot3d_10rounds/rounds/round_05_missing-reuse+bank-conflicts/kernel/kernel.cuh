// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Round 5 (Missing reuse): each thread now owns two vertically adjacent 4-cell groups
// (rows j and j+1). The north neighbour of row j+1 and the south neighbour of row j are the
// centre rows already held in registers, so only row j-1 and row j+2 are fetched from memory:
// 6 float4 loads per plane per 8 cells instead of 8 per 8 cells (20 B/cell -> 17 B/cell).
// The z axis is split over two blockIdx.z chunks so the warp count stays at round 4's level
// and the grid gets finer for 142 SMs. No shared memory is used, so the bank-conflict
// padding guidance has nothing to apply to; the west/east halo still comes from __shfl of the
// adjacent lane's registers with one predicated scalar load for lanes 0 and 31 only.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

#define HS_YB 2                       // output rows per thread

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

__global__ void __launch_bounds__(128, 4)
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
    const int GX = (nx + 3) >> 2;                     // groups of 4 cells along x
    const int xg_stride = gridDim.x * blockDim.x;
    const int j_stride = gridDim.y * blockDim.y * HS_YB;
    const int xg0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = (blockIdx.y * blockDim.y + threadIdx.y) * HS_YB;

    // z chunk owned by this block (chunks partition [0,nz), last one truncated)
    const int zc = (nz + (int)gridDim.z - 1) / (int)gridDim.z;
    const int k0 = (int)blockIdx.z * zc;
    if (k0 >= nz) return;
    const int k1 = (k0 + zc < nz) ? (k0 + zc) : nz;
    const int offPrev = (k0 > 0) ? (k0 - 1) * xy : 0;  // bottom plane of the window
    const int offCur = k0 * xy;

    const bool vec = ((nx & 3) == 0) &&
                     (((reinterpret_cast<unsigned long long>(tIn) |
                        reinterpret_cast<unsigned long long>(tOut) |
                        reinterpret_cast<unsigned long long>(p)) & 15ULL) == 0ULL);

    if (!vec) {
        for (int jr = j0; jr < ny; jr += j_stride) {
            const int jend = (jr + HS_YB < ny) ? (jr + HS_YB) : ny;
            for (int xg = xg0; xg < GX; xg += xg_stride)
                for (int j = jr; j < jend; ++j)
                    for (int ii = xg * 4; ii < nx && ii < xg * 4 + 4; ++ii)
                        for (int k = k0; k < k1; ++k)
                            hs_cell(tIn, p, tOut, ii, j, k, nx, ny, nz, xy,
                                    sdc, ce, cw, cn, cs, ct, cb, cc);
        }
        return;
    }

    // Shuffle path needs every lane of a warp active and holding 4 adjacent columns of the
    // same row: 32 threads per block row, exact one-shot coverage, no partial groups.
    const bool wfast = ((int)blockDim.x == 32) && ((nx & 127) == 0) &&
                       (GX == xg_stride) &&
                       ((ny % ((int)blockDim.y * HS_YB)) == 0) &&
                       (ny == (int)(gridDim.y * blockDim.y * HS_YB));

    if (wfast) {
        const int i  = xg0 << 2;                      // 4 columns per thread
        const int j  = j0;                            // output rows j and j+1
        const int j1 = j + 1;
        const int yn = (j == 0) ? j : j - 1;                              // north row (clamped)
        const int ys = (j1 >= ny - 1) ? (ny - 1) : (j1 + 1);              // south row (clamped)
        const int offC0 = i + j * nx;
        const int offC1 = i + j1 * nx;
        const int offN  = i + yn * nx;
        const int offS  = i + ys * nx;
        const bool atW = (i == 0);
        const bool atE = (i + 4 >= nx);

        float4 prev0 = hs_ld4(tIn + offC0 + offPrev);
        float4 prev1 = hs_ld4(tIn + offC1 + offPrev);
        float4 cur0  = hs_ld4(tIn + offC0 + offCur);
        float4 cur1  = hs_ld4(tIn + offC1 + offCur);

        // the loop loads nxt (next plane, both rows), the two outer rows (j-1, j+2) and the
        // two power rows; rows j and j+1 serve as each other's inner north/south neighbour
#pragma unroll 2
        for (int k = k0; k < k1 - 1; ++k) {
            const int off  = k * xy;
            const int offn = off + xy;
            const float4 nxt0 = hs_ld4(tIn + offC0 + offn);
            const float4 nxt1 = hs_ld4(tIn + offC1 + offn);
            const float4 cN   = hs_ld4(tIn + offN + off);
            const float4 cS   = hs_ld4(tIn + offS + off);
            const float4 pw0  = hs_ld4(p + offC0 + off);
            const float4 pw1  = hs_ld4(p + offC1 + off);

            float w0 = __shfl_up_sync(0xffffffffu, cur0.w, 1);
            float e0 = __shfl_down_sync(0xffffffffu, cur0.x, 1);
            float w1 = __shfl_up_sync(0xffffffffu, cur1.w, 1);
            float e1 = __shfl_down_sync(0xffffffffu, cur1.x, 1);
            if (threadIdx.x == 0) {
                w0 = atW ? cur0.x : tIn[offC0 + off - 1];
                w1 = atW ? cur1.x : tIn[offC1 + off - 1];
            }
            if (threadIdx.x == 31) {
                e0 = atE ? cur0.w : tIn[offC0 + off + 4];
                e1 = atE ? cur1.w : tIn[offC1 + off + 4];
            }

            float4 r0, r1;
            hs_apply(r0, cur0, prev0, nxt0, cN,  cur1, pw0, w0, e0,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_apply(r1, cur1, prev1, nxt1, cur0, cS,  pw1, w1, e1,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_st4(tOut + offC0 + off, r0);
            hs_st4(tOut + offC1 + off, r1);
            prev0 = cur0; prev1 = cur1;
            cur0 = nxt0;  cur1 = nxt1;
        }
        {   // last plane of the chunk: at the global top its top neighbour is itself
            const int k = k1 - 1;
            const int off = k * xy;
            const bool gtop = (k == nz - 1);
            const float4 nxt0 = gtop ? cur0 : hs_ld4(tIn + offC0 + off + xy);
            const float4 nxt1 = gtop ? cur1 : hs_ld4(tIn + offC1 + off + xy);
            const float4 cN   = hs_ld4(tIn + offN + off);
            const float4 cS   = hs_ld4(tIn + offS + off);
            const float4 pw0  = hs_ld4(p + offC0 + off);
            const float4 pw1  = hs_ld4(p + offC1 + off);

            float w0 = __shfl_up_sync(0xffffffffu, cur0.w, 1);
            float e0 = __shfl_down_sync(0xffffffffu, cur0.x, 1);
            float w1 = __shfl_up_sync(0xffffffffu, cur1.w, 1);
            float e1 = __shfl_down_sync(0xffffffffu, cur1.x, 1);
            if (threadIdx.x == 0) {
                w0 = atW ? cur0.x : tIn[offC0 + off - 1];
                w1 = atW ? cur1.x : tIn[offC1 + off - 1];
            }
            if (threadIdx.x == 31) {
                e0 = atE ? cur0.w : tIn[offC0 + off + 4];
                e1 = atE ? cur1.w : tIn[offC1 + off + 4];
            }

            float4 r0, r1;
            hs_apply(r0, cur0, prev0, nxt0, cN,  cur1, pw0, w0, e0,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_apply(r1, cur1, prev1, nxt1, cur0, cS,  pw1, w1, e1,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_st4(tOut + offC0 + off, r0);
            hs_st4(tOut + offC1 + off, r1);
        }
        return;
    }

    // generic vector path: same layout, halo columns fetched with scalar global loads
    for (int jr = j0; jr < ny; jr += j_stride) {
        const int jend = (jr + HS_YB < ny) ? (jr + HS_YB) : ny;
        for (int j = jr; j < jend; ++j) {
            const int yn = (j == 0) ? j : j - 1;
            const int ys = (j == ny - 1) ? j : j + 1;
            const int baseC = j * nx;
            const int baseN = yn * nx;
            const int baseS = ys * nx;
            for (int xg = xg0; xg < GX; xg += xg_stride) {
                const int i = xg * 4;
                if (i + 4 > nx) {                     // partial group (odd nx only)
                    for (int ii = i; ii < nx; ++ii)
                        for (int k = k0; k < k1; ++k)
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

                float4 prev = hs_ld4(tIn + offC + offPrev);
                float4 cur  = hs_ld4(tIn + offC + offCur);
#pragma unroll 2
                for (int k = k0; k < k1 - 1; ++k) {
                    const int off = k * xy;
                    const float4 nxt = hs_ld4(tIn + offC + off + xy);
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
                {
                    const int k = k1 - 1;
                    const int off = k * xy;
                    const bool gtop = (k == nz - 1);
                    const float4 nxt = gtop ? cur : hs_ld4(tIn + offC + off + xy);
                    const float4 cN = hs_ld4(tIn + offN + off);
                    const float4 cS = hs_ld4(tIn + offS + off);
                    const float4 pw = hs_ld4(p + offC + off);
                    const float cL = tIn[offL + off];
                    const float cR = tIn[offR + off];

                    float4 r;
                    hs_apply(r, cur, prev, nxt, cN, cS, pw, cL, cR,
                             sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
                    hs_st4(tOut + offC + off, r);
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
    const dim3 block(32, 4, 1);
    const int gx = ((nx + 3) / 4 + 31) / 32;
    const int gy = (ny + 4 * HS_YB - 1) / (4 * HS_YB);
    const int gz = (nz >= 4) ? 2 : 1;
    const dim3 grid(gx, gy, gz);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
