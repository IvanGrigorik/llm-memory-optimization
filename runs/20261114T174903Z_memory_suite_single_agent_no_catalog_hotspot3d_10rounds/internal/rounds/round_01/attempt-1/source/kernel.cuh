// Shared-memory tiled seven-point stencil.
// Tile: 64x8 output columns, all 8 z planes; 256 threads, 2 columns/thread.
// Input tile is staged in shared memory with aligned float4 loads.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

#define TX 64
#define TY 8
#define ROWS 10
#define PAD 68
#define NPLANES 8
#define SMEM_FLOATS (NPLANES * ROWS * PAD)

__global__ __launch_bounds__(256, 4)
void hotspotOpt1(float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, 
        float cn, float cs,
        float ct, float cb, 
        float cc) 
{
    __shared__ float s[SMEM_FLOATS];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int x0 = blockIdx.x * TX;
    const int y0 = blockIdx.y * TY;
    const int xy = nx * ny;

    // Interior: 64 aligned floats per (z,y) row, loaded as float4.
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        int i = tid + it * 256;
        int chunk = i & 15;
        int row = i >> 4;
        int z = row / ROWS;
        int yy = row - z * ROWS;
        int gy = y0 + yy - 1;
        gy = gy < 0 ? 0 : (gy >= ny ? ny - 1 : gy);
        int gx = x0 + chunk * 4;
        if (gx > nx - 4) gx = nx - 4;
        float4 v = *reinterpret_cast<const float4*>(tIn + z * xy + gy * nx + gx);
        *reinterpret_cast<float4*>(&s[row * PAD + chunk * 4]) = v;
    }
    // x halos: one column on each side of every row.
    if (tid < 160) {
        int side = tid & 1;
        int row = tid >> 1;
        int z = row / ROWS;
        int yy = row - z * ROWS;
        int gy = y0 + yy - 1;
        gy = gy < 0 ? 0 : (gy >= ny ? ny - 1 : gy);
        int gx = side ? (x0 - 1) : (x0 + TX);
        gx = gx < 0 ? 0 : (gx >= nx ? nx - 1 : gx);
        s[row * PAD + (side ? 65 : 64)] = tIn[z * xy + gy * nx + gx];
    }
    __syncthreads();

    const int tx = threadIdx.x;      // 0..31
    const int ty = threadIdx.y;      // 0..7
    const int yy = ty + 1;
    const int gy = y0 + ty;
    const int gx0 = x0 + tx;
    const int base = gy * nx + gx0;

    const int iA = tx;
    const int iB = tx + 32;
    const int wA = (tx == 0) ? 65 : (tx - 1);
    const int eA = tx + 1;
    const int wB = tx + 31;
    const int eB = (tx == 31) ? 64 : (tx + 33);

    const int crow = ROWS * PAD;
    const int rb = yy * PAD;

    float bA = s[rb + iA];
    float cA = bA;
    float tA = s[rb + crow + iA];
    float bB = s[rb + iB];
    float cB = bB;
    float tB = s[rb + crow + iB];

    #pragma unroll
    for (int z = 0; z < 8; ++z) {
        const int zb = z * crow + rb;
        const int nr = zb - PAD;
        const int sr = zb + PAD;
        float wA0 = s[zb + wA], eA0 = s[zb + eA];
        float nA0 = s[nr + iA], sA0 = s[sr + iA];
        float wB0 = s[zb + wB], eB0 = s[zb + eB];
        float nB0 = s[nr + iB], sB0 = s[sr + iB];

        int off = z * xy + base;
        float pA0 = p[off];
        float pB0 = p[off + 32];

        tOut[off] = cc*cA + cw*wA0 + ce*eA0 + cs*sA0 + cn*nA0
                  + cb*bA + ct*tA + sdc*pA0 + ct*80.0f;
        tOut[off + 32] = cc*cB + cw*wB0 + ce*eB0 + cs*sB0 + cn*nB0
                       + cb*bB + ct*tB + sdc*pB0 + ct*80.0f;

        bA = cA; cA = tA;
        bB = cB; cB = tB;
        if (z < 6) {
            tA = s[zb + 2 * crow + iA];
            tB = s[zb + 2 * crow + iB];
        } else if (z == 6) {
            tA = cA;
            tB = cB;
        }
    }
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferShared);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));
    static const cudaError_t attr_status = cudaFuncSetAttribute(
        hotspotOpt1, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (attr_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(attr_status));
    const dim3 block(32, 8, 1);
    const dim3 grid((nx + TX - 1) / TX, (ny + TY - 1) / TY, 1);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
