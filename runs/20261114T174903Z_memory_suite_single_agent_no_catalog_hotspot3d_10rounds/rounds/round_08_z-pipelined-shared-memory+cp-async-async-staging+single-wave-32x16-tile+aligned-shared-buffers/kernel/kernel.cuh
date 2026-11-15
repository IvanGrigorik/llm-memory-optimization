// Z-pipelined shared-memory stencil: 32x16 tile, 256 threads, 16 outputs/thread.
// Three shared z-plane buffers let cp.async load z+3 while computing z.
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(s)), "l"(g));
}
__device__ __forceinline__ void cp_async4(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s)), "l"(g));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template<int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Load one z-plane of a 32x16 tile: 18 rows x 32 interior floats plus 2 halos.
// side 0 stores the right (east) halo, side 1 stores the left (west) halo.
__device__ __forceinline__ void load_plane(int z, int b, int x0, int y0,
                                           int nx, int ny, int xy,
                                           const float* __restrict__ tIn,
                                           float* s_int, float* s_hal) {
    int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid < 144) {
        int chunk = tid & 7;
        int yy = tid >> 3;                 // 0..17
        int gy = y0 + yy - 1;
        gy = gy < 0 ? 0 : (gy >= ny ? ny - 1 : gy);
        int gx = x0 + chunk * 4;
        cp_async16(s_int + (b * 18 + yy) * 32 + chunk * 4,
                   tIn + z * xy + gy * nx + gx);
    }
    if (tid < 36) {
        int side = tid & 1;
        int yy = tid >> 1;                 // 0..17
        int gy = y0 + yy - 1;
        gy = gy < 0 ? 0 : (gy >= ny ? ny - 1 : gy);
        int gx = side ? (x0 - 1) : (x0 + 32);
        gx = gx < 0 ? 0 : (gx >= nx ? nx - 1 : gx);
        cp_async4(s_hal + (b * 18 + yy) * 2 + side,
                  tIn + z * xy + gy * nx + gx);
    }
    cp_commit();
}

__global__ __launch_bounds__(256, 4)
void hotspotOpt1(float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, 
        float cn, float cs,
        float ct, float cb, 
        float cc) 
{
    __shared__ __align__(16) float s_int[3 * 18 * 32];
    __shared__ __align__(16) float s_hal[3 * 18 * 2];

    const int tx = threadIdx.x;              // 0..31
    const int ty = threadIdx.y;              // 0..7
    const int x0 = blockIdx.x * 32;
    const int y0 = blockIdx.y * 16;
    const int xy = nx * ny;
    const int x  = x0 + tx;
    const int yA = y0 + ty;
    const int yB = yA + 8;
    const int cA = x + yA * nx;
    const int cB = x + yB * nx;
    const int rowA = ty + 1;
    const int rowB = ty + 9;

    // Preload planes 0,1,2 (three committed cp.async groups).
    load_plane(0, 0, x0, y0, nx, ny, xy, tIn, s_int, s_hal);
    load_plane(1, 1, x0, y0, nx, ny, xy, tIn, s_int, s_hal);
    load_plane(2, 2, x0, y0, nx, ny, xy, tIn, s_int, s_hal);

    float prevA = 0.0f, prevB = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b  = i % 3;
        const int bn = (i + 1) % 3;
        if (i < 6) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();

        const int rA = (b * 18 + rowA) * 32;
        const int rB = (b * 18 + rowB) * 32;
        const int nA = (b * 18 + rowA - 1) * 32;
        const int sA = (b * 18 + rowA + 1) * 32;
        const int nB = (b * 18 + rowB - 1) * 32;
        const int sB = (b * 18 + rowB + 1) * 32;
        const int hA = (b * 18 + rowA) * 2;
        const int hB = (b * 18 + rowB) * 2;
        const int tA = (bn * 18 + rowA) * 32;
        const int tB = (bn * 18 + rowB) * 32;

        float ctrA = s_int[rA + tx];
        float ctrB = s_int[rB + tx];
        float botA = (i == 0) ? ctrA : prevA;
        float botB = (i == 0) ? ctrB : prevB;
        float topA = (i == 7) ? ctrA : s_int[tA + tx];
        float topB = (i == 7) ? ctrB : s_int[tB + tx];

        // s_hal[...,0] is the east halo, s_hal[...,1] is the west halo.
        float wA = (tx == 0)  ? s_hal[hA + 1] : s_int[rA + tx - 1];
        float eA = (tx == 31) ? s_hal[hA + 0] : s_int[rA + tx + 1];
        float wB = (tx == 0)  ? s_hal[hB + 1] : s_int[rB + tx - 1];
        float eB = (tx == 31) ? s_hal[hB + 0] : s_int[rB + tx + 1];
        float nA0 = s_int[nA + tx], sA0 = s_int[sA + tx];
        float nB0 = s_int[nB + tx], sB0 = s_int[sB + tx];

        int offA = i * xy + cA;
        int offB = i * xy + cB;
        float pA = __ldcg(p + offA);
        float pB = __ldcg(p + offB);

        float outA = cc * ctrA + cw * wA + ce * eA + cs * sA0 + cn * nA0
                   + cb * botA + ct * topA + sdc * pA + ct * 80.0f;
        float outB = cc * ctrB + cw * wB + ce * eB + cs * sB0 + cn * nB0
                   + cb * botB + ct * topB + sdc * pB + ct * 80.0f;
        __stcg(tOut + offA, outA);
        __stcg(tOut + offB, outB);

        prevA = ctrA;
        prevB = ctrB;
        __syncthreads();
        if (i + 3 < 8)
            load_plane(i + 3, b, x0, y0, nx, ny, xy, tIn, s_int, s_hal);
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
    const dim3 grid((nx + 31) / 32, (ny + 15) / 16, 1);
    hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz, ce, cw, cn, cs, ct, cb, cc);
}
