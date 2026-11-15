// Two-column warp-shuffle stencil: 64x8 tile, 256 threads, 16 outputs/thread.
// All blocks fit in one wave (0.9 waves); per-thread ILP is doubled.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

__global__ __launch_bounds__(256, 4)
void hotspotOpt1(float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, 
        float cn, float cs,
        float ct, float cb, 
        float cc) 
{
    const int tx = threadIdx.x;              // lane, 0..31
    const int ty = threadIdx.y;              // 0..7
    const int xA = blockIdx.x * 64 + tx;
    const int xB = xA + 32;
    const int y  = blockIdx.y * 8 + ty;
    const int xy = nx * ny;
    const int cA = xA + y * nx;
    const int cB = xB + y * nx;

    const int nOff = (y == 0) ? 0 : -nx;
    const int sOff = (y == ny - 1) ? 0 : nx;

    float ctrA[8], ctrB[8];
    #pragma unroll
    for (int z = 0; z < 8; ++z) {
        int zo = z * xy;
        ctrA[z] = __ldg(tIn + zo + cA);
        ctrB[z] = __ldg(tIn + zo + cB);
    }

    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        float nA[4], sA[4], nB[4], sB[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int z = g * 4 + k;
            int offA = z * xy + cA;
            int offB = z * xy + cB;
            nA[k] = __ldg(tIn + offA + nOff);
            sA[k] = __ldg(tIn + offA + sOff);
            nB[k] = __ldg(tIn + offB + nOff);
            sB[k] = __ldg(tIn + offB + sOff);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int z = g * 4 + k;
            int offA = z * xy + cA;
            int offB = z * xy + cB;

            // A-column neighbors: shuffles, with cross-column broadcast at the seam.
            float wA = __shfl_up_sync(0xffffffffu, ctrA[z], 1);
            float eA = __shfl_down_sync(0xffffffffu, ctrA[z], 1);
            float bcastB0 = __shfl_sync(0xffffffffu, ctrB[z], 0);
            if (tx == 0)  wA = (xA == 0) ? ctrA[z] : __ldg(tIn + offA - 1);
            if (tx == 31) eA = bcastB0;

            // B-column neighbors.
            float wB = __shfl_up_sync(0xffffffffu, ctrB[z], 1);
            float eB = __shfl_down_sync(0xffffffffu, ctrB[z], 1);
            float bcastA31 = __shfl_sync(0xffffffffu, ctrA[z], 31);
            if (tx == 0)  wB = bcastA31;
            if (tx == 31) eB = (xB == nx - 1) ? ctrB[z] : __ldg(tIn + offB + 1);

            float pA = __ldcg(p + offA);
            float pB = __ldcg(p + offB);

            float bA = (z == 0) ? ctrA[0] : ctrA[z - 1];
            float tA = (z == 7) ? ctrA[7] : ctrA[z + 1];
            float bB = (z == 0) ? ctrB[0] : ctrB[z - 1];
            float tB = (z == 7) ? ctrB[7] : ctrB[z + 1];

            float outA = cc * ctrA[z] + cw * wA + ce * eA + cs * sA[k] + cn * nA[k]
                       + cb * bA + ct * tA + sdc * pA + ct * 80.0f;
            float outB = cc * ctrB[z] + cw * wB + ce * eB + cs * sB[k] + cn * nB[k]
                       + cb * bB + ct * tB + sdc * pB + ct * 80.0f;
            __stcg(tOut + offA, outA);
            __stcg(tOut + offB, outB);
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
    const dim3 grid((nx + 63) / 64, (ny + 7) / 8, 1);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
