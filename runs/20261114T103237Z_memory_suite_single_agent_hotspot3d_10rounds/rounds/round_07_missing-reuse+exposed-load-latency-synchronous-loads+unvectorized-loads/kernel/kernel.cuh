// Rodinia Hotspot3D -- seven-point stencil, shared-memory tile + cp.async, z accumulated.
#pragma once
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <stdexcept>

#define TY      8
#define TR      10
#define SSTR    136
#define NS      5
#define NTHR    512

// Scalar fallback for shapes the fast path does not cover (unused for 512x512x8).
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

// Async stage of one z-plane tile: 10 rows (8 owned + halo) x 128 columns plus the two
// halo columns per row. Row layout: [3] = west halo, [4..131] = data, [132] = east halo.
__device__ __forceinline__ void stage_plane(float* dst, const float4* in4, const float* tIn,
                                            int tid, int j0, int gx0, int nx, int ny,
                                            int nx4, int n4, int xy, int zp)
{
    if (tid < TR * 32) {
        int row = tid >> 5;
        int c4  = tid & 31;
        int gr  = j0 - 1 + row;
        if (gr < 0) gr = 0; else if (gr >= ny) gr = ny - 1;
        __pipeline_memcpy_async(&dst[row * SSTR + 4 + (c4 << 2)],
                                in4 + zp * n4 + gr * nx4 + (gx0 >> 2) + c4, 16);
    } else if (tid < TR * 32 + 2 * TR) {
        int k    = tid - TR * 32;
        int row  = k >> 1;
        int side = k & 1;
        int gr   = j0 - 1 + row;
        if (gr < 0) gr = 0; else if (gr >= ny) gr = ny - 1;
        int gc = side ? (gx0 + 128) : (gx0 - 1);
        if (gc < 0) gc = 0; else if (gc >= nx) gc = nx - 1;
        __pipeline_memcpy_async(&dst[row * SSTR + (side ? 132 : 3)],
                                tIn + zp * xy + gr * nx + gc, 4);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Block (64,8) = 512 threads owns 128 columns x 8 rows; each thread 2 columns of one row
// over all nz planes (4096 warps total). Five cp.async stages, wait_group(2), so three
// plane loads are always in flight. cb/ct are accumulated across planes in registers.
__global__ void __launch_bounds__(NTHR) hotspotOpt1(
        float *p, float* tIn, float *tOut, float sdc,
        int nx, int ny, int nz,
        float ce, float cw, float cn, float cs,
        float ct, float cb, float cc)
{
    __shared__ __align__(16) float sm[NS][TR][SSTR];

    const float amb_temp = 80.0f;
    const int xy  = nx * ny;
    const int nx4 = nx >> 2;
    const int n4  = xy >> 2;
    const int nx2 = nx >> 1;
    const int n2  = xy >> 1;

    const int tx   = threadIdx.x;             // 0..63
    const int ty   = threadIdx.y;             // 0..7
    const int lane = tx & 31;
    const int tid  = tx + (ty << 6);
    const int gx0  = blockIdx.x << 7;
    const int i    = gx0 + (tx << 1);
    const int j0   = blockIdx.y * TY;
    const int j    = j0 + ty;

    const float4 * __restrict__ in4 = (const float4 *)tIn;
    const float2 * __restrict__ p2  = (const float2 *)p;
    float2       * __restrict__ o2  = (float2 *)tOut;

    const int b2 = (i >> 1) + j * nx2;

    stage_plane(&sm[0][0][0], in4, tIn, tid, j0, gx0, nx, ny, nx4, n4, xy, 0);
    stage_plane(&sm[1][0][0], in4, tIn, tid, j0, gx0, nx, ny, nx4, n4, xy, (nz > 1 ? 1 : 0));
    stage_plane(&sm[2][0][0], in4, tIn, tid, j0, gx0, nx, ny, nx4, n4, xy, (nz > 2 ? 2 : 0));

    float2 ap, ac, an;                        // output planes z-1, z, z+1
    ap.x = ap.y = 0.f;
    ac = ap; an = ap;
    const float ctamb = ct * amb_temp;

    for (int z = 0; z < nz; ++z) {
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();

        const int s = z % NS;
        const float* rN = &sm[s][ty][0];
        const float* rC = &sm[s][ty + 1][0];
        const float* rS = &sm[s][ty + 2][0];
        const int o = 4 + (tx << 1);
        const float2 vN = *(const float2*)(rN + o);
        const float2 vC = *(const float2*)(rC + o);
        const float2 vS = *(const float2*)(rS + o);
        float wC = __shfl_up_sync(0xffffffffu, vC.y, 1);
        float eC = __shfl_down_sync(0xffffffffu, vC.x, 1);
        if (lane == 0)  wC = rC[o - 1];
        if (lane == 31) eC = rC[o + 2];
        const float2 pw = p2[b2 + z * n2];

        ac.x += cc*vC.x + cw*wC   + ce*vC.y + cs*vS.x + cn*vN.x + sdc*pw.x + ctamb;
        ac.y += cc*vC.y + cw*vC.x + ce*eC   + cs*vS.y + cn*vN.y + sdc*pw.y + ctamb;
        ap.x += ct*vC.x; ap.y += ct*vC.y;
        an.x += cb*vC.x; an.y += cb*vC.y;
        if (z == 0)    { ac.x += cb*vC.x; ac.y += cb*vC.y; }
        if (z == nz-1) { ac.x += ct*vC.x; ac.y += ct*vC.y; }

        if (z >= 1) o2[b2 + (z - 1) * n2] = ap;

        ap = ac; ac = an;
        an.x = an.y = 0.f;

        const int zp = z + 3;
        if (zp < nz) {
            stage_plane(&sm[zp % NS][0][0], in4, tIn, tid, j0, gx0, nx, ny, nx4, n4, xy, zp);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }
    o2[b2 + (nz - 1) * n2] = ap;
}

inline void launch_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cache_status =
        cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferShared);
    if (cache_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cache_status));

    if ((nx % 128) == 0 && (ny % TY) == 0 && nz >= 1) {
        dim3 block(64, TY, 1);
        dim3 grid(nx / 128, ny / TY, 1);
        hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                     ce, cw, cn, cs, ct, cb, cc);
    } else {
        dim3 block(64, 4, 1);
        dim3 grid((nx + 63) / 64, (ny + 3) / 4, 1);
        hotspotOpt1_scalar<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                            ce, cw, cn, cs, ct, cb, cc);
    }
}
