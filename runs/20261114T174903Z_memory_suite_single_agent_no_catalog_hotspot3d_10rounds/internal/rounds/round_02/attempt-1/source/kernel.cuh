// Shared-memory tiled seven-point stencil, 32x8 tile, full occupancy.
// 256 threads, one (x,y) column per thread, all 8 z planes.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

#define TX 32
#define TY 8
#define ROWS 10
#define PAD 36
#define NPLANES 8
#define SMEM_FLOATS (NPLANES * ROWS * PAD)

__global__ __launch_bounds__(256, 6)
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

    // 32 aligned interior floats per (z,y) row, loaded as float4.
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int i = tid + it * 256;
        if (i < 640) {
            int chunk = i & 7;
            int row = i >> 3;
            int z = row / ROWS;
            int yy = row - z * ROWS;
            int gy = y0 + yy - 1;
            gy = gy < 0 ? 0 : (gy >= ny ? ny - 1 : gy);
            int gx = x0 + chunk * 4;
            float4 v = *reinterpret_cast<const float4*>(tIn + z * xy + gy * nx + gx);
            *reinterpret_cast<float4*>(&s[row * PAD + chunk * 4]) = v;
        }
    }
    // One halo column on each side of every row.
    if (tid < 160) {
        int side = tid & 1;
        int row = tid >> 1;
        int z = row / ROWS;
        int yy = row - z * ROWS;
        int gy = y0 + yy - 1;
        gy = gy < 0 ? 0 : (gy >= ny ? ny - 1 : gy);
        int gx = side ? (x0 - 1) : (x0 + TX);
        gx = gx < 0 ? 0 : (gx >= nx ? nx - 1 : gx);
        s[row * PAD + (side ? 33 : 32)] = tIn[z * xy + gy * nx + gx];
    }
    __syncthreads();

    const int tx = threadIdx.x;      // 0..31
    const int ty = threadIdx.y;      // 0..7
    const int yy = ty + 1;
    const int gy = y0 + ty;
    const int gx = x0 + tx;
    const int base = gy * nx + gx;

    const int wIdx = (tx == 0) ? 33 : (tx - 1);
    const int eIdx = (tx == 31) ? 32 : (tx + 1);
    const int crow = ROWS * PAD;
    const int rb = yy * PAD;

    float b = s[rb + tx];
    float c = b;
    float t = s[rb + crow + tx];

    #pragma unroll
    for (int z = 0; z < 8; ++z) {
        const int zb = z * crow + rb;
        float w = s[zb + wIdx];
        float e = s[zb + eIdx];
        float n = s[zb - PAD + tx];
        float so = s[zb + PAD + tx];

        int off = z * xy + base;
        float pv = p[off];

        tOut[off] = cc*c + cw*w + ce*e + cs*so + cn*n
                  + cb*b + ct*t + sdc*pv + ct*80.0f;

        b = c; c = t;
        if (z < 6) t = s[zb + 2 * crow + tx];
        else if (z == 6) t = c;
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
