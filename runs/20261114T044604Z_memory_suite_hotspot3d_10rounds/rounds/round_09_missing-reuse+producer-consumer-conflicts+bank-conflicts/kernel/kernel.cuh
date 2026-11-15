// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Round 9 (Missing reuse + Producer-consumer conflicts + Bank conflicts, on round 8):
// every block now stages its 128-column x 8-row x nz input tile (plus one halo row on each
// side and the west/east halo columns) and its power tile in shared memory, filled with
// cp.async in a 4-deep pipeline. An input row is therefore read from L2 once per block
// instead of three times (centre + north + south), no global load feeding the current
// plane's FMAs is still in flight, and round 8's two divergent scalar halo loads become
// async 4 B copies. Staged rows are 16 B aligned with a 4-float pad and the halo columns
// sit outside the data, so every shared access is a conflict-free LDS.128 / STS.128.
// Arithmetic order, clamps, geometry and the scalar/generic fallbacks are round 8's.
#pragma once
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <stdexcept>

// staged-tile geometry (fast path only)
#define HS_BX 32                 // lanes along x, 4 cells each -> 128 columns
#define HS_BY 8                  // output rows per block
#define HS_NT (HS_BX * HS_BY)    // threads per block
#define HS_COLS 128              // columns staged per block
#define HS_ROW 136               // floats per staged row (16 B aligned)
#define HS_OFF 4                 // index of column 0 inside a staged row
#define HS_IN_ROWS 10            // 8 owned rows + north/south halo rows
#define HS_PW_ROWS 8             // power rows (no halo needed)
#define HS_STAGE ((HS_IN_ROWS + HS_PW_ROWS) * HS_ROW)
#define HS_S 4                   // pipeline depth (3 planes prefetched)

__device__ __forceinline__ float4 hs_ld4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void hs_st4(float* ptr, const float4& v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

__device__ __forceinline__ int hs_clamp(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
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

// stage one plane of the block tile (input rows + power rows) with async copies.
// column arguments are absolute; the shared row holds column colbase..colbase+127
// at index HS_OFF, with the west halo at HS_OFF-1 and the east halo at HS_OFF+HS_COLS.
__device__ __forceinline__ void hs_stage_plane(float* __restrict__ sb,
        const float* __restrict__ tIn, const float* __restrict__ p,
        int colbase, int rowbase, int k, int nx, int ny, int xy)
{
    const int tid = threadIdx.y * HS_BX + threadIdx.x;
    const int koff = k * xy;                 // start of the plane

    // 10 staged input rows x 128 columns, 16 B per thread
    for (int idx = tid; idx < HS_IN_ROWS * 32; idx += HS_NT) {
        const int r = idx >> 5;
        const int c = (idx & 31) << 2;
        const int j = hs_clamp(rowbase + r - 1, 0, ny - 1);
        __pipeline_memcpy_async(sb + r * HS_ROW + HS_OFF + c,
                                tIn + koff + j * nx + colbase + c, 16);
    }
    // power rows: exactly one 16 B copy per thread
    {
        const int r = tid >> 5;
        const int c = (tid & 31) << 2;
        __pipeline_memcpy_async(sb + (HS_IN_ROWS + r) * HS_ROW + HS_OFF + c,
                                p + koff + (rowbase + r) * nx + colbase + c, 16);
    }
    // west / east halo columns, 4 B each, so the compute loop needs no scalar load
    if (tid < HS_IN_ROWS * 2) {
        const int r = tid >> 1;
        const bool west = ((tid & 1) == 0);
        const int j = hs_clamp(rowbase + r - 1, 0, ny - 1);
        const int col = hs_clamp(west ? (colbase - 1) : (colbase + HS_COLS), 0, nx - 1);
        __pipeline_memcpy_async(sb + r * HS_ROW + (west ? (HS_OFF - 1) : (HS_OFF + HS_COLS)),
                                tIn + koff + j * nx + col, 4);
    }
}

__global__ void __launch_bounds__(HS_NT, 2)
hotspotOpt1(const float* __restrict__ p, const float* __restrict__ tIn,
        float* __restrict__ tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw,
        float cn, float cs,
        float ct, float cb,
        float cc)
{
    __shared__ __align__(16) float smem[HS_S * HS_STAGE];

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

    // shared-tile path: exact one-shot coverage of a 128 x 8 tile of the whole z column
    const bool wfast = ((int)blockDim.x == HS_BX) && ((int)blockDim.y == HS_BY) &&
                       ((nx & (HS_COLS - 1)) == 0) && ((ny & (HS_BY - 1)) == 0) &&
                       (nz > 0) &&
                       ((int)gridDim.x == (nx / HS_COLS)) &&
                       ((int)gridDim.y == (ny / HS_BY));

    if (wfast) {
        const int colbase = blockIdx.x * HS_COLS;
        const int rowbase = blockIdx.y * HS_BY;
        const int j = rowbase + threadIdx.y;
        const int i = colbase + (threadIdx.x << 2);
        const int lrow = threadIdx.y + 1;              // staged row of this thread's row
        const int o = HS_OFF + (threadIdx.x << 2);     // 16 B aligned column offset
        const int outbase = i + j * nx;
        const bool atW = (i == 0);
        const bool atE = (i + 4 >= nx);
        const int klast = nz - 1;

        // prologue: prefetch planes 0 .. HS_S-2, one commit group per plane
        for (int s = 0; s < HS_S - 1; ++s) {
            if (s < nz)
                hs_stage_plane(smem + s * HS_STAGE, tIn, p, colbase, rowbase, s, nx, ny, xy);
            __pipeline_commit();
        }

        float4 prev = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll 2
        for (int k = 0; k < nz; ++k) {
            // planes k and k+1 are resident once at most one group is outstanding
            __pipeline_wait_prior(HS_S - 3);
            __syncthreads();

            const float* st  = smem + (k & (HS_S - 1)) * HS_STAGE;
            const float* stn = (k < klast)
                    ? (smem + ((k + 1) & (HS_S - 1)) * HS_STAGE) : st;

            const float4 cur = *reinterpret_cast<const float4*>(st + lrow * HS_ROW + o);
            const float4 cN  = *reinterpret_cast<const float4*>(st + (lrow - 1) * HS_ROW + o);
            const float4 cS  = *reinterpret_cast<const float4*>(st + (lrow + 1) * HS_ROW + o);
            const float4 nxt = *reinterpret_cast<const float4*>(stn + lrow * HS_ROW + o);
            const float4 pw  = *reinterpret_cast<const float4*>(
                    st + (HS_IN_ROWS + threadIdx.y) * HS_ROW + o);

            float wv = __shfl_up_sync(0xffffffffu, cur.w, 1);
            float ev = __shfl_down_sync(0xffffffffu, cur.x, 1);
            if (threadIdx.x == 0)  wv = atW ? cur.x : st[lrow * HS_ROW + HS_OFF - 1];
            if (threadIdx.x == 31) ev = atE ? cur.w : st[lrow * HS_ROW + HS_OFF + HS_COLS];

            const float4 pv = (k == 0) ? cur : prev;   // bottom plane clamps to itself
            float4 r;
            hs_apply(r, cur, pv, nxt, cN, cS, pw, wv, ev,
                     sdc, ce, cw, cn, cs, ct, cb, cc, amb_temp);
            hs_st4(tOut + outbase + k * xy, r);
            prev = cur;

            // refill the stage of plane k-1 (already consumed) and keep the group count
            const int kn = k + HS_S - 1;
            if (kn < nz)
                hs_stage_plane(smem + (kn & (HS_S - 1)) * HS_STAGE, tIn, p,
                               colbase, rowbase, kn, nx, ny, xy);
            __pipeline_commit();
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
    // the staged tile lives in shared memory, so ask for the full shared carveout
    static const cudaError_t attr_status = cudaFuncSetAttribute(hotspotOpt1,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (attr_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(attr_status));
    const dim3 block(HS_BX, HS_BY, 1);
    const int gx = ((nx + 3) / 4 + HS_BX - 1) / HS_BX;
    const int gy = (ny + HS_BY - 1) / HS_BY;
    const dim3 grid(gx, gy, 1);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
