// Vectorized two-column warp-shuffle stencil: each thread owns an adjacent
// (x, x+1) pair, loaded/stored as float2. This halves memory instructions and
// replaces the four cross-column shuffles with two seam shuffles.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

__device__ __forceinline__ float2 ldcg2(const float2* p) {
    float2 r;
    asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ void stcg2(float2* p, float2 v) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(v.x), "f"(v.y));
}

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
    const int x  = blockIdx.x * 64 + 2 * tx; // even, pair is (x, x+1)
    const int y  = blockIdx.y * 8 + ty;
    const int xy = nx * ny;
    const int c  = x + y * nx;

    const int nOff = (y == 0) ? 0 : -nx;
    const int sOff = (y == ny - 1) ? 0 : nx;

    // Center pairs for all z: 8 float2 loads.
    float2 ctr[8];
    #pragma unroll
    for (int z = 0; z < 8; ++z)
        ctr[z] = __ldg(reinterpret_cast<const float2*>(tIn + z * xy + c));

    // Grouped prefetch of N/S/power pairs, four z-planes at a time.
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        float2 nn[4], ss[4], pp[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int z = g * 4 + k;
            int off = z * xy + c;
            nn[k] = __ldg(reinterpret_cast<const float2*>(tIn + off + nOff));
            ss[k] = __ldg(reinterpret_cast<const float2*>(tIn + off + sOff));
            pp[k] = ldcg2(reinterpret_cast<const float2*>(p + off));
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int z = g * 4 + k;
            int off = z * xy + c;
            float a = ctr[z].x, b = ctr[z].y;

            // W of a = previous thread's b; E of b = next thread's a.
            float wA = __shfl_up_sync(0xffffffffu, b, 1);
            float eB = __shfl_down_sync(0xffffffffu, a, 1);
            if (tx == 0)  wA = (x == 0) ? a : __ldg(tIn + off - 1);
            if (tx == 31) eB = (x + 1 == nx - 1) ? b : __ldg(tIn + off + 2);

            float botA = (z == 0) ? ctr[0].x : ctr[z - 1].x;
            float topA = (z == 7) ? ctr[7].x : ctr[z + 1].x;
            float botB = (z == 0) ? ctr[0].y : ctr[z - 1].y;
            float topB = (z == 7) ? ctr[7].y : ctr[z + 1].y;

            float outA = cc * a + cw * wA + ce * b + cs * ss[k].x + cn * nn[k].x
                       + cb * botA + ct * topA + sdc * pp[k].x + ct * 80.0f;
            float outB = cc * b + cw * a + ce * eB + cs * ss[k].y + cn * nn[k].y
                       + cb * botB + ct * topB + sdc * pp[k].y + ct * 80.0f;
            stcg2(reinterpret_cast<float2*>(tOut + off), make_float2(outA, outB));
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
