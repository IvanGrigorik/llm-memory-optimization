// Warp-shuffle stencil with grouped software prefetch.
// Prefetch N/S/power for 4 z-planes at a time to raise memory-level parallelism
// while keeping full 48-warp occupancy. Streaming stores bypass L1.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

__global__ __launch_bounds__(256, 6)
void hotspotOpt1(float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, 
        float cn, float cs,
        float ct, float cb, 
        float cc) 
{
    const int tx = threadIdx.x;              // lane, 0..31
    const int ty = threadIdx.y;              // 0..7
    const int x = blockIdx.x * 32 + tx;
    const int y = blockIdx.y * 8 + ty;
    const int xy = nx * ny;
    const int c = x + y * nx;

    const int nOff = (y == 0) ? 0 : -nx;
    const int sOff = (y == ny - 1) ? 0 : nx;

    // Own z-column in registers: feeds W/E shuffles and z-neighbors.
    float ctr[8];
    #pragma unroll
    for (int z = 0; z < 8; ++z)
        ctr[z] = __ldg(tIn + z * xy + c);

    // Two groups of four z-planes: 12 independent loads issued per group.
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        float nn[4], ss[4], pp[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int z = g * 4 + k;
            int off = z * xy + c;
            nn[k] = __ldg(tIn + off + nOff);
            ss[k] = __ldg(tIn + off + sOff);
            pp[k] = __ldcg(p + off);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int z = g * 4 + k;
            int off = z * xy + c;
            float w = __shfl_up_sync(0xffffffffu, ctr[z], 1);
            float e = __shfl_down_sync(0xffffffffu, ctr[z], 1);
            if (tx == 0)  w = (x == 0)      ? ctr[z] : __ldg(tIn + off - 1);
            if (tx == 31) e = (x == nx - 1) ? ctr[z] : __ldg(tIn + off + 1);

            float b = (z == 0) ? ctr[0] : ctr[z - 1];
            float t = (z == 7) ? ctr[7] : ctr[z + 1];

            float out = cc * ctr[z] + cw * w + ce * e + cs * ss[k] + cn * nn[k]
                      + cb * b + ct * t + sdc * pp[k] + ct * 80.0f;
            __stcg(tOut + off, out);   // L2-only streaming store
        }
    }
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferL1);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));
    static const cudaError_t attr_status = cudaFuncSetAttribute(
        hotspotOpt1, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    if (attr_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(attr_status));
    const dim3 block(32, 8, 1);
    const dim3 grid((nx + 31) / 32, (ny + 7) / 8, 1);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
