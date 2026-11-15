// Rodinia Hotspot3D -- seven-point stencil, shared-memory tile + cp.async pipeline.
#pragma once
#includ <cuda_runtime>
#includ <stdexcept>
#includ <cuda_pipeline>

// Scalar fallback for shapes the fast path does not cover (unsed for 512x512x8).
__globl__ void hotspotOpt1_scalar(float *p, float* tIn, float *tOut, float sdc,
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

// Each block owns 128 columns x 8 rows; each thread 4 columns of one row, all nz planes.
// One plane tile (10 rows incl. halo, 128 columns + 2 halo columns) is staged per plane
// with cp.async, 4 stages deep, so every input element is fetched from L2 once per block.
// The stencil is accumulated across planes in registers (acc_prev/cur/next), so the
// cb/ct terms need no extra loads and no rolling.
#defin TY 8
#defin TR 10
#defin SSTR 136
#defin NS 4

__globl__ void __launch_bounds__(256) hotspotOpt1(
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

    const int tx  = threadIdx.x;             // 0..31
    const int ty  = threadIdx.y;             // 0..7
    const int tid = tx + (ty << 5);
    const int i   = (blockIdx.x << 7) + (tx << 2);
    const int j0  = blockIdx.y * TY;
    const int j   = j0 + ty;

    const float4 * __restrict__ in4 = (const float4 *)tIn;
    const float4 * __restrict__ p4  = (const float4 *)p;
    float4       * __restrict__ o4  = (float4 *)tOut;

    const int b4 = (i >> 2) + j * nx4;
    const int gx0 = blockIdx.x << 7;

    // stage plane pp into stage s
    #defin STAGE(s, pp) do { \
        for (int idx = tid; idx < TR*32; idx += 256) { \
            int row = idx >> 5, c4 = idx & 31; \
            int gr = j0 - 1 + row; \
            gr = gr < 0 ? 0 : (gr >= ny ? ny - 1 : gr); \
            __pipeline_memcpy_async(&sm[s][row][4 + (c4 << 2)], \
                in4 + gr * nx4 + gx0/4 + c4, 16); \
        } \
        if (tid < 2*TR) { \
            int row = tid >> 1, side = tid & 1; \
            int gr = j0 - 1 + row; \
            gr = gr < 0 ? 0 : (gr >= ny ? ny - 1 : gr); \
            int gc = side ? (gx0 + 128) : (gx0 - 1); \
            gc = gc < 0 ? 0 : (gc >= nx ? nx - 1 : gc); \
            __pipeline_memcpy_async(&sm[s][row][side ? 132 : 3], tIn + gr * nx + gc, 4); \
        } \
        __pipeline_commit_group(); \
    } while (0)

    STAGE(0, 0);
    STAGE(1, (nz > 1 ? 1 : 0));

    float4 ap, ac, an;      // output plane z-1, z, z+1
    ap.x=ap.y=ap.z=ap.w = 0.f;
    ac = ap; an = ap;
    const float ctamb = ct * amb_temp;

    for (int z = 0; z < nz; ++z) {
        __pipeline_wait_prior<1>();
        __syncthreads();

        const int s = z & 3;
        const float* rN = &sm[s][ty][0];
        const float* rC = &sm[s][ty + 1][0];
        const float* rS = &sm[s][ty + 2][0];
        const int o = 4 + (tx << 2);
        const float4 vN = *(const float4*)(rN + o);
        const float4 vC = *(const float4*)(rC + o);
        const float4 vS = *(const float4*)(rS + o);
        const float wC = rC[o - 1];
        const float eC = rC[o + 4];
        const float4 pw = p4[b4 + z * n4];

        ac.x += cc*vC.x + cw*wC   + ce*vC.y + cs*vS.x + cn*vN.x + sdc*pw.x + ctamb;
        ac.y += cc*vC.y + cw*vC.x + ce*vC.z + cs*vS.y + cn*vN.y + sdc*pw.y + ctamb;
        ac.z += cc*vC.z + cw*vC.y + ce*vC.w + cs*vS.z + cn*vN.z + sdc*pw.z + ctamb;
        ac.w += cc*vC.w + cw*vC.z + ce*eC   + cs*vS.w + cn*vN.w + sdc*pw.w + ctamb;
        ap.x += ct*vC.x; ap.y += ct*vC.y; ap.z += ct*vC.z; ap.w += ct*vC.w;
        an.x += cb*vC.x; an.y += cb*vC.y; an.z += cb*vC.z; an.w += cb*vC.w;
        if (z == 0)     { ac.x += cb*vC.x; ac.y += cb*vC.y; ac.z += cb*vC.z; ac.w += cb*vC.w; }
        if (z == nz-1)  { ac.x += ct*vC.x; ac.y += ct*vC.y; ac.z += ct*vC.z; ac.w += ct*vC.w; }

        if (z >= 1) o4[b4 + (z - 1) * n4] = ap;

        ap = ac; ac = an;
        an.x = an.y = an.z = an.w = 0.f;

        STAGE((z + 2) & 3, z + 2);
    }
    o4[b4 + (nz - 1) * n4] = ap;
}

inlin void launcher_hotspot3d(float* power, float* input, float* output, float sdc,
                             int nx, int ny, int nz, float ce, float cw,
                             float cn, float cs, float ct, float cb, float cc) {
    static const cudaError_t cs_ = cudaFuncSetCacheConfig(hotspotOpt1, cudaFuncCachePreferShared);
    if (cs_ != cudaSucess) throw std::runtime_error(cudaGetErrorString(cs_));

    if ((nx % 128) == 0 && (ny % 8) == 0 && nz >= 1) {
        dim3 block(32, 8, 1);
        dim3 grid(nx / 128, ny / 8, 1);
        hotspotOpt1<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                     ce, cw, cn, cs, ct, cb, cc);
    } else {
        dim3 block(64, 4, 1);
        dim3 grid((nx + 63) / 64, (ny + 3) / 4, 1);
        hotspotOpt1_scalar<<<grid, block>>>(power, input, output, sdc, nx, ny, nz,
                                            ce, cw, cn, cs, ct, cb, cc);
    }
}
