// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Round 6: attacks the exposed load latency directly. The z axis is split into two 4-plane
// chunks (blockIdx.z), halving each thread's dependent load->compute->store chain and
// quadrupling the block count; the block is now 32x4 = 128 threads with
// __launch_bounds__(128,8), i.e. 8 blocks / 32 warps resident per SM instead of 2 blocks /
// 16 warps, so twice as many independent memory streams are in flight. The per-plane
// register window (cur reused as the next plane's bottom neighbour, branchless top clamp
// via min(k+1,nz-1)) and the float4 / __shfl west-east halo of round 4 are unchanged, as is
// the arithmetic order. No global->shared staging exists here, so the cp.async
// producer/consumer pipeline has nothing to apply to; the load/use serialisation is broken
// by occupancy plus a 2x unrolled k loop.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

#define HS_ZC 4                       // planes per thread (z chunk)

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

__global__ void __launch_bounds__(128, 8)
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

    // plane chunk owned by this block (chunks partition [0,nz), last one truncated)
    const int k0 = (int)blockIdx.z * HS_ZC;
    if (k0 >= nz) return;
    const int k1 = (k0 + HS_ZC < nz) ? (k0 + HS_ZC) : nz;

    const bool vec = ((nx & 3) == 0) &&
                     (((reinterpret_cast<unsigned long long>(tIn) |
                        reinterpret_cast<unsigned long long>(tOut) |
                        reinterpret_cast<unsigned long long>(p)) & 15ULL) == 0ULL);

    if (!vec) {
        for (int j = j0; j < ny; j += j_stride)
            for (int xg = xg0; xg < GX; xg += xg_stride)
                for (int ii = xg * 4; ii < nx && ii < xg * 4 + 4; ++ii)
                    for (int k = k0; k < k1; ++k)
                        hs_cell(tIn, p, tOut, ii, j, k, nx, ny, nz, xy,
                                sdc, ce, cw, cn, cs, ct, cb, cc);
        return;
    }

    // Shuffle path needs every lane of a warp active and holding 4 adjacent columns of the
    // same row: 32 threads per block row, exact one-shot coverage, no partial groups.
    const bool wfast = ((int)blockDim.x == 32) && ((nx & 127) == 0) &&
                       (GX == xg_stride) &&
                       (ny == (int)(gridDim.y * blockDim.y)) &&
                       (nz == (int)gridDim.z * HS_ZC);

    if (wfast) {
        const int i  = xg0 << 2;                  // 4 columns per thread
        const int j  = j0;
        if (j >= ny) return;
        const int yn = (j == 0) ? j : j - 1;
        const int ys = (j == ny - 1) ? j : j + 1;
        const int offC = i + j * nx;
        const int offN = i + yn * nx;
        const int offS = i + ys * nx;
        const bool atW = (i == 0);
        const bool atE = (i + 4 >= nx);

        const int kb = (k0 == 0) ? 0 : (k0 - 1);
        float4 prev = hs_ld4(tIn + offC + kb * xy);   // bottom neighbour of the chunk
        float4 cur  = hs_ld4(tIn + offC + k0 * xy);

        // 2x unroll: two planes of independent N/S/power/top float4 loads in flight per
        // step; the top clamp is branchless so no load is guarded.
#pragma unroll 2
        for (int k = k0; k < k1; ++k) {
            const int off = k * xy;
            const int kt  = (k + 1 < nz) ? (k + 1) : (nz - 1);
            const float4 nxt = hs_ld4(tIn + offC + kt * xy);
            const float4 cN  = hs_ld4(tIn + offN + off);
            const float4 cS  = hs_ld4(tIn + offS + off);
            const float4 pw  = hs_ld4(p + offC + off);

            float wv = __shfl_up_sync(0xffffffffu, cur.w, 1);
            float ev = __shfl_down_sync(0xffffffffu, cur.x, 1);
            if (threadIdx.x == 0)  wv = atW ? cur.x : tIn[offC + off - 1];
            if (threadIdx.x == 31) ev = atE ? cur.w : tIn[offC + off + 4];

            float4 r;
            hs_apply(r, cur, prev, nxt, cN, cS, pw, wv, ev,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_st4(tOut + offC + off, r);
            prev = cur;
            cur = nxt;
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

            const int kb = (k0 == 0) ? 0 : (k0 - 1);
            float4 prev = hs_ld4(tIn + offC + kb * xy);
            float4 cur  = hs_ld4(tIn + offC + k0 * xy);
#pragma unroll 2
            for (int k = k0; k < k1; ++k) {
                const int off = k * xy;
                const int kt  = (k + 1 < nz) ? (k + 1) : (nz - 1);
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
    const dim3 block(32, 4, 1);
    const int gx = ((nx + 3) / 4 + 31) / 32;
    const int gy = (ny + 3) / 4;
    const int gz = (nz + HS_ZC - 1) / HS_ZC;
    const dim3 grid(gx, gy, gz);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
