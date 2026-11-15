// Rodinia Hotspot3D -- vectorized seven-point stencil, 2 rows per thread.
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

// Each thread owns 4 consecutive columns of TWO adjacent rows, so the row a thread
// needs as "south" of its first row is its own second row (already in registers) and
// vice versa for "north". That halves the halo loads: 6 x 128-bit loads per plane for
// 8 cells instead of 4 for 4. z is rolled in registers, W/E come from warp shuffles.
__global__ void __launch_bounds__(256) hotspotOpt1(
        float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, float cn, float cs,
        float ct, float cb, float cc)
{
    const float amb_temp = 80.0f;
    const int xy  = nx * ny;
    const int nx4 = nx >> 2;
    const int n4  = xy >> 2;

    const int tx   = threadIdx.x;                    // 0..31
    const int lane = tx & 31;
    const int i    = (blockIdx.x * blockDim.x + tx) << 2;
    const int ja   = (blockIdx.y * blockDim.y + threadIdx.y) << 1;
    const int jb   = ja + 1;

    const int zchunk = (nz + gridDim.z - 1) / gridDim.z;
    const int z0 = blockIdx.z * zchunk;
    if (z0 >= nz) return;
    int z1 = z0 + zchunk; if (z1 > nz) z1 = nz;

    const int ba = (i >> 2) + ja * nx4;
    const int bb = (i >> 2) + jb * nx4;
    const int na4 = (ja == 0)      ? ba : ba - nx4;
    const int sb4 = (jb == ny - 1) ? bb : bb + nx4;

    const float4 * __restrict__ in4 = (const float4 *)tIn;
    const float4 * __restrict__ p4  = (const float4 *)p;
    float4       * __restrict__ o4  = (float4 *)tOut;

    const bool firstCol = (i == 0);
    const bool lastCol  = (i + 3 == nx - 1);
    const int  basea    = i + ja * nx;
    const int  baseb    = i + jb * nx;

    const int zp0 = (z0 > 0) ? z0 - 1 : 0;
    const int zn0 = (z0 + 1 < nz) ? z0 + 1 : nz - 1;

    float4 ta1 = in4[ba + zp0 * n4];
    float4 ta2 = in4[ba + z0  * n4];
    float4 ta3 = in4[ba + zn0 * n4];
    float4 tb1 = in4[bb + zp0 * n4];
    float4 tb2 = in4[bb + z0  * n4];
    float4 tb3 = in4[bb + zn0 * n4];

    for (int z = z0; z < z1; ++z) {
        const float4 na  = in4[na4 + z * n4];
        const float4 sb  = in4[sb4 + z * n4];
        const float4 pwa = p4 [ba  + z * n4];
        const float4 pwb = p4 [bb  + z * n4];
        const int zt = (z + 2 < nz) ? (z + 2) : (nz - 1);
        const float4 ta4 = in4[ba + zt * n4];
        const float4 tb4 = in4[bb + zt * n4];

        float wla = __shfl_up_sync(0xffffffffu, ta2.w, 1);
        float era = __shfl_down_sync(0xffffffffu, ta2.x, 1);
        float wlb = __shfl_up_sync(0xffffffffu, tb2.w, 1);
        float erb = __shfl_down_sync(0xffffffffu, tb2.x, 1);
        if (lane == 0) {
            wla = firstCol ? ta2.x : tIn[basea + z * xy - 1];
            wlb = firstCol ? tb2.x : tIn[baseb + z * xy - 1];
        }
        if (lane == 31) {
            era = lastCol ? ta2.w : tIn[basea + z * xy + 4];
            erb = lastCol ? tb2.w : tIn[baseb + z * xy + 4];
        }

        float4 oa, ob;
        oa.x = cc*ta2.x + cw*wla   + ce*ta2.y + cs*tb2.x + cn*na.x + cb*ta1.x + ct*ta3.x + sdc*pwa.x + ct*amb_temp;
        oa.y = cc*ta2.y + cw*ta2.x + ce*ta2.z + cs*tb2.y + cn*na.y + cb*ta1.y + ct*ta3.y + sdc*pwa.y + ct*amb_temp;
        oa.z = cc*ta2.z + cw*ta2.y + ce*ta2.w + cs*tb2.z + cn*na.z + cb*ta1.z + ct*ta3.z + sdc*pwa.z + ct*amb_temp;
        oa.w = cc*ta2.w + cw*ta2.z + ce*era   + cs*tb2.w + cn*na.w + cb*ta1.w + ct*ta3.w + sdc*pwa.w + ct*amb_temp;
        ob.x = cc*tb2.x + cw*wlb   + ce*tb2.y + cs*sb.x  + cn*ta2.x + cb*tb1.x + ct*tb3.x + sdc*pwb.x + ct*amb_temp;
        ob.y = cc*tb2.y + cw*tb2.x + ce*tb2.z + cs*sb.y  + cn*ta2.y + cb*tb1.y + ct*tb3.y + sdc*pwb.y + ct*amb_temp;
        ob.z = cc*tb2.z + cw*tb2.y + ce*tb2.w + cs*sb.z  + cn*ta2.z + cb*tb1.z + ct*tb3.z + sdc*pwb.z + ct*amb_temp;
        ob.w = cc*tb2.w + cw*tb2.z + ce*erb   + cs*sb.w  + cn*ta2.w + cb*tb1.w + ct*tb3.w + sdc*pwb.w + ct*amb_temp;
        o4[ba + z * n4] = oa;
        o4[bb + z * n4] = ob;

        ta1 = ta2; ta2 = ta3; ta3 = ta4;
        tb1 = tb2; tb2 = tb3; tb3 = tb4;
    }
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferL1);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));

    const int BX = 32, TY = 8, ZSPLIT = 2;      // 2 rows per thread -> 16 rows per block
    if ((nx % (4 * BX)) == 0 && (ny % (2 * TY)) == 0 && nz >= 2) {
        dim3 block(BX, TY, 1);
        dim3 grid(nx / (4 * BX), ny / (2 * TY), ZSPLIT);
        hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                     ce, cw, cn, cs, ct, cb, cc);
    } else {
        dim3 block(64, 4, 1);
        dim3 grid((nx + 63) / 64, (ny + 3) / 4, 1);
        hotspotOpt1_scalar<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                            ce, cw, cn, cs, ct, cb, cc);
    }
}
