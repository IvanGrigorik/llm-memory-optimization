// Rodinia Hotspot3D -- vectorized seven-point stencil (float4, 4 x-cells per thread).
#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

// Scalar fallback for shapes the vector path does not cover (unused for 512x512x8).
__global__ void hotspotOpt1_scalar(float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, float cn, float cs,
        float ct, float cb, float cc)
{
    float amb_temp = 80.0f;
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int j = blockDim.y * blockIdx.y + threadIdx.y;
    int c = i + j * nx;
    int xy = nx * ny;
    int W = (i == 0)    ? c : c - 1;
    int E = (i == nx-1) ? c : c + 1;
    int N = (j == 0)    ? c : c - nx;
    int S = (j == ny-1) ? c : c + nx;
    float temp1, temp2, temp3;
    temp1 = temp2 = tIn[c];
    temp3 = tIn[c+xy];
    tOut[c] = cc*temp2 + cw*tIn[W] + ce*tIn[E] + cs*tIn[S]
        + cn*tIn[N] + cb*temp1 + ct*temp3 + sdc*p[c] + ct*amb_temp;
    c += xy; W += xy; E += xy; N += xy; S += xy;
    for (int k = 1; k < nz-1; ++k) {
        temp1 = temp2; temp2 = temp3; temp3 = tIn[c+xy];
        tOut[c] = cc*temp2 + cw*tIn[W] + ce*tIn[E] + cs*tIn[S]
            + cn*tIn[N] + cb*temp1 + ct*temp3 + sdc*p[c] + ct*amb_temp;
        c += xy; W += xy; E += xy; N += xy; S += xy;
    }
    temp1 = temp2; temp2 = temp3;
    tOut[c] = cc*temp2 + cw*tIn[W] + ce*tIn[E] + cs*tIn[S]
        + cn*tIn[N] + cb*temp1 + ct*temp3 + sdc*p[c] + ct*amb_temp;
}

// 4 x-cells per thread (one 128-bit load per row/z), W/E halo from warp shuffles, z
// rolled in registers. The next plane's own row is prefetched before the current
// compute so four loads stay in flight, and the index is clamped instead of branched
// so the body can be unrolled.
__global__ void __launch_bounds__(512) hotspotOpt1(
        float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, float cn, float cs,
        float ct, float cb, float cc)
{
    const float amb_temp = 80.0f;
    const int xy  = nx * ny;
    const int nx4 = nx >> 2;
    const int n4  = xy >> 2;

    const int tx   = threadIdx.x;
    const int lane = tx & 31;
    const int i    = (blockIdx.x * blockDim.x + tx) << 2;
    const int j    = blockIdx.y * blockDim.y + threadIdx.y;

    const int zchunk = (nz + gridDim.z - 1) / gridDim.z;
    const int z0 = blockIdx.z * zchunk;
    if (z0 >= nz) return;
    int z1 = z0 + zchunk; if (z1 > nz) z1 = nz;

    const int b4  = (i >> 2) + j * nx4;
    const int nb4 = (j == 0)      ? b4 : b4 - nx4;
    const int sb4 = (j == ny - 1) ? b4 : b4 + nx4;

    const float4 * __restrict__ in4 = (const float4 *)tIn;
    const float4 * __restrict__ p4  = (const float4 *)p;
    float4       * __restrict__ o4  = (float4 *)tOut;

    const bool firstCol = (i == 0);
    const bool lastCol  = (i + 3 == nx - 1);
    const int  base     = i + j * nx;

    float4 t2 = in4[b4 + z0 * n4];
    float4 t1 = in4[b4 + (z0 > 0 ? z0 - 1 : 0) * n4];
    float4 t3 = in4[b4 + (z0 + 1 < nz ? z0 + 1 : nz - 1) * n4];

    #pragma unroll 2
    for (int z = z0; z < z1; ++z) {
        const float4 n  = in4[nb4 + z * n4];
        const float4 s  = in4[sb4 + z * n4];
        const float4 pw = p4 [b4  + z * n4];
        const int zp = (z + 2 < nz) ? (z + 2) : (nz - 1);
        const float4 t4 = in4[b4 + zp * n4];          // own row of plane z+1

        float wl = __shfl_up_sync(0xffffffffu, t2.w, 1);
        float er = __shfl_down_sync(0xffffffffu, t2.x, 1);
        if (lane == 0)  { if (firstCol) wl = t2.x; else wl = tIn[base + z * xy - 1]; }
        if (lane == 31) { if (lastCol)  er = t2.w; else er = tIn[base + z * xy + 4]; }

        float4 o;
        o.x = cc*t2.x + cw*wl   + ce*t2.y + cs*s.x + cn*n.x + cb*t1.x + ct*t3.x + sdc*pw.x + ct*amb_temp;
        o.y = cc*t2.y + cw*t2.x + ce*t2.z + cs*s.y + cn*n.y + cb*t1.y + ct*t3.y + sdc*pw.y + ct*amb_temp;
        o.z = cc*t2.z + cw*t2.y + ce*t2.w + cs*s.z + cn*n.z + cb*t1.z + ct*t3.z + sdc*pw.z + ct*amb_temp;
        o.w = cc*t2.w + cw*t2.z + ce*er   + cs*s.w + cn*n.w + cb*t1.w + ct*t3.w + sdc*pw.w + ct*amb_temp;
        o4[b4 + z * n4] = o;

        t1 = t2; t2 = t3; t3 = t4;
    }
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferL1);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));

    const int BX = 64, TY = 8, ZSPLIT = 2;
    if ((nx % (4 * BX)) == 0 && (ny % TY) == 0 && nz >= 2) {
        dim3 block(BX, TY, 1);
        dim3 grid(nx / (4 * BX), ny / TY, ZSPLIT);
        hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                     ce, cw, cn, cs, ct, cb, cc);
    } else {
        dim3 block(64, 4, 1);
        dim3 grid((nx + 63) / 64, (ny + 3) / 4, 1);
        hotspotOpt1_scalar<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                            ce, cw, cn, cs, ct, cb, cc);
    }
}
