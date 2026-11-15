// Copyright (c)2008-2011 University of Virginia. See LICENSE.
// Rodinia 3.1, yuhc/gpu-rodinia 9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4.
// Round 3: the block stages its whole input tile (128 columns x 8 rows x nz planes)
// in shared memory once, so every input element is fetched from L2/DRAM ~1.25x
// instead of ~3x (cur + north + south), and the west/east neighbours are read from
// that tile instead of two stride-16B scalar global loads that wasted 3/4 of each
// fetched sector. Still 4 cells per thread (float4) and the k loop keeps the
// register window prev/cur/next, so the arithmetic order is unchanged.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

#define HS_JT 8                    // rows per block tile
#define HS_XT 128                  // columns per block tile (4 per thread)
#define HS_SROWS (HS_JT + 2)       // staged rows (one halo row each side)
#define HS_NZMAX 8

__device__ __forceinline__ float4 hs_ld4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void hs_st4(float* ptr, const float4& v) {
    *reinterpret_cast<float4*>(ptr) = v;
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
    __shared__ __align__(16) float tile[HS_NZMAX][HS_SROWS][HS_XT];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int lastx = (int)blockDim.x - 1;

    const bool fast = ((nx & 3) == 0) && (nz >= 1) && (nz <= HS_NZMAX) &&
        ((((unsigned long long)tIn | (unsigned long long)tOut |
           (unsigned long long)p) & 15ULL) == 0ULL);

    if (!fast) {                       // generic reference-form fallback
        const int gx = gridDim.x * blockDim.x;
        const int gy = gridDim.y * blockDim.y;
        for (int j = blockIdx.y * blockDim.y + ty; j < ny; j += gy)
            for (int ii = blockIdx.x * blockDim.x + tx; ii < nx; ii += gx)
                for (int k = 0; k < nz; ++k)
                    hs_cell(tIn, p, tOut, ii, j, k, nx, ny, nz, xy,
                            sdc, ce, cw, cn, cs, ct, cb, cc);
        return;
    }

    const int i0 = blockIdx.x * HS_XT;
    const int j0 = blockIdx.y * HS_JT;
    const int col = tx << 2;
    const int i = i0 + col;

    // ---- stage the tile: nz*HS_SROWS (plane,row) pairs, one warp per pair ----
    const int npr = nz * HS_SROWS;
    for (int base = 0; base < npr; base += HS_JT) {
        const int pr = base + ty;
        if (pr < npr) {
            const int k = pr / HS_SROWS;
            const int r = pr - k * HS_SROWS;
            int jr = j0 + r - 1;
            jr = jr < 0 ? 0 : (jr > ny - 1 ? ny - 1 : jr);
            const int gb = jr * nx + k * xy;
            float4 v;
            if (i + 4 <= nx) {
                v = hs_ld4(tIn + gb + i);
            } else {
                const int c0 = (i < nx) ? i : nx - 1;
                const int c1 = (i + 1 < nx) ? i + 1 : nx - 1;
                const int c2 = (i + 2 < nx) ? i + 2 : nx - 1;
                const int c3 = (i + 3 < nx) ? i + 3 : nx - 1;
                v.x = tIn[gb + c0]; v.y = tIn[gb + c1];
                v.z = tIn[gb + c2]; v.w = tIn[gb + c3];
            }
            hs_st4(&tile[k][r][col], v);
        }
    }
    __syncthreads();

    const int j = j0 + ty;
    if (j < ny) {
        const int pbase = j * nx + i;
        if (i + 4 <= nx) {
            const int rowc = ty + 1;                     // centre row of this thread
            const int wcol = col ? (col - 1) : 0;
            const int ecol = (col + 4 < HS_XT) ? (col + 4) : (HS_XT - 1);
            float4 prev = hs_ld4(&tile[0][rowc][col]);   // plane 0 centre row
            float4 cur = prev;
#pragma unroll 4
            for (int k = 0; k < nz; ++k) {
                const int kt = (k + 1 < nz) ? (k + 1) : k;   // branchless top clamp
                const float4 cN = hs_ld4(&tile[k][ty][col]);
                const float4 cS = hs_ld4(&tile[k][ty + 2][col]);
                const float4 nxt = hs_ld4(&tile[kt][rowc][col]);
                const float4 pw = hs_ld4(p + pbase + k * xy);
                float wv = tile[k][rowc][wcol];
                float ev = tile[k][rowc][ecol];
                if (tx == 0)      wv = (i == 0) ? cur.x : tIn[pbase + k * xy - 1];
                if (tx == lastx)  ev = (i + 4 >= nx) ? cur.w : tIn[pbase + k * xy + 4];

                float4 r;
                r.x = cc * cur.x + cw * wv    + ce * cur.y + cs * cS.x + cn * cN.x + cb * prev.x + ct * nxt.x + sdc * pw.x + ct * amb_temp;
                r.y = cc * cur.y + cw * cur.x + ce * cur.z + cs * cS.y + cn * cN.y + cb * prev.y + ct * nxt.y + sdc * pw.y + ct * amb_temp;
                r.z = cc * cur.z + cw * cur.y + ce * cur.w + cs * cS.z + cn * cN.z + cb * prev.z + ct * nxt.z + sdc * pw.z + ct * amb_temp;
                r.w = cc * cur.w + cw * cur.z + ce * ev    + cs * cS.w + cn * cN.w + cb * prev.w + ct * nxt.w + sdc * pw.w + ct * amb_temp;

                hs_st4(tOut + pbase + k * xy, r);
                prev = cur;
                cur = nxt;
            }
        } else {                                  // partial column group (odd nx)
            for (int ii = i; ii < nx; ++ii)
                for (int k = 0; k < nz; ++k)
                    hs_cell(tIn, p, tOut, ii, j, k, nx, ny, nz, xy,
                            sdc, ce, cw, cn, cs, ct, cb, cc);
        }
    }
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferShared);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));
    const dim3 block(32, HS_JT, 1);
    const int gx = (nx + HS_XT - 1) / HS_XT;
    const int gy = (ny + HS_JT - 1) / HS_JT;
    const dim3 grid(gx, gy, 1);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
