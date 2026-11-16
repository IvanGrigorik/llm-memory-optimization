// Scatter-add (embedding-bag backward). Round 6 vs round 2: table written exactly ONCE
// per row: no memset, no atomic RMW for ordinary rows (fused clear + no cross-block atomics).
// passes: hist buckets -> scan(offsets+cursors+biglist) -> bucketed scatter -> zero big buckets
// -> main: block b<bins owns rows [b<<shift,(b+1)<<shift), sorts bucket (uint16 rel keys),
// each warp owns a contiguous row range, sums runs 4-deep, __stcs-stores each row once
// (zeros untouched). blocks>=bins: chunks of big buckets, warp element slices, atomics.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;
constexpr int SA_TILE = 4096;
constexpr int SA_THR = 512;
constexpr int SA_WRP = SA_THR / 32;
constexpr int SA_WSL = SA_TILE / SA_WRP;
constexpr int SA_SNT = 0xFFFF;
constexpr int SA_BNS = 2048;
constexpr int SA_STH = 1024;
constexpr int SA_HTL = 16384;
constexpr int SA_HTH = 256;

__device__ __forceinline__ float4 sa_row(const float* __restrict__ g, int p, int l) {
    return __ldcs(reinterpret_cast<const float4*>(g + (long long)p * SA_DIM) + l);
}
__device__ __forceinline__ void sa_st(int r, float4 v, int l, float* __restrict__ t) {
    __stcs(reinterpret_cast<float4*>(t + (std::size_t)r * SA_DIM) + l, v);
}
__device__ __forceinline__ void sa_zr(int r, int l, float* __restrict__ t) {
    __stcs(reinterpret_cast<float4*>(t + (std::size_t)r * SA_DIM) + l, make_float4(0,0,0,0));
}
__device__ __forceinline__ void sa_em(int r, float4 a, int l, float* __restrict__ t) {
    float* d = t + (std::size_t)r * SA_DIM + 4*l;
    atomicAdd(d+0,a.x); atomicAdd(d+1,a.y); atomicAdd(d+2,a.z); atomicAdd(d+3,a.w);
}
__device__ __forceinline__ float4 sa_sum(const float* __restrict__ g, const int* v, int j, int e, int l) {
    float4 a = make_float4(0,0,0,0);
    int k = j;
    for (; k+4 <= e; k += 4) {
        float4 g0 = sa_row(g,v[k+0],l), g1 = sa_row(g,v[k+1],l);
        float4 g2 = sa_row(g,v[k+2],l), g3 = sa_row(g,v[k+3],l);
        a.x += (g0.x+g1.x)+(g2.x+g3.x); a.y += (g0.y+g1.y)+(g2.y+g3.y);
        a.z += (g0.z+g1.z)+(g2.z+g3.z); a.w += (g0.w+g1.w)+(g2.w+g3.w);
    }
    for (; k < e; ++k) { float4 g = sa_row(g,v[k],l); a.x+=g.x; a.y+=g.y; a.z+=g.z; a.w+=g.w; }
    return a;
}
__device__ __forceinline__ int sa_rend(const ushort* k, int j, int lim, int rr, int l) {
    int e = j;
    while (e < lim) {
        int i = e + l;
        bool m = (i < lim) && ((int)k[i] == rr);
        unsign b = __ballot_sync(0xffffffffu, m);
        if (b == 0xffffffffu) e += 32; else { e += __ffs(~b)-1; break; }
    }
    return e;
}
__device__ __forceinline__ int sa_lb(const ushort* k, int c, int v) {
    int lo = 0, hi = c;
    while (lo < hi) { int m = (lo+hi)>>1; if ((int)k[m] < v) lo = m+1; else hi = m; }
    return lo;
}
__device__ __forceinline__ void sa_sort(ushort* k, int* v, int c, int t) {
    int n = 1; while (n < c) n <<= 1;
    for (int s = 2; s <= n; s <<= 1)
        for (int d = s>>1; d > 0; d >>= 1) {
            for (int i = t; i < n; i += SA_THR) {
                int x = i ^ d;
                if (x > i) {
                    bool a = ((i & s) == 0);
                    int p = k[i], q = k[x];
                    if ((p > q) == a) {
                        k[i] = (ushort)q; k[x] = (ushort)p;
                        int tv = v[i]; v[i] = v[x]; v[x] = tv;
                    }
                }
            }
            __syncthreads();
        }
}

__global__ void sa_hist(const int* __restrict__ ix, long long n, int sh, int bn, int* __restrict__ cnt) {
    __shared__ int h[SA_BNS];
    for (int i = threadIdx.x; i < SA_BNS; i += blockDim.x) h[i] = 0;
    __syncthreads();
    long long st = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x; i < n; i += st)
        atomicAdd(&h[ix[i] >> sh], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < bn; i += blockDim.x)
        if (h[i]) atomicAdd(&cnt[i], h[i]);
}

__global__ void sa_scan(int bn, int* __restrict__ of, int* __restrict__ cu,
                        int2* __restrict__ bl, int* __restrict__ nb) {
    __shared__ int h[SA_BNS];
    int t = threadIdx.x;
    for (int i = t; i < SA_BNS; i += SA_STH) h[i] = (i < bn) ? of[i] : 0;
    __syncthreads();
    for (int o = 1; o < SA_BNS; o <<= 1) {
        int a = 0, b = 0;
        if (t >= o) a = h[t-o];
        if (t + SA_STH >= o) b = h[t + SA_STH - o];
        __syncthreads();
        h[t] += a; h[t + SA_STH] += b;
        __syncthreads();
    }
    int p0 = (t > 0) ? h[t-1] : 0;
    int p1 = h[t + SA_STH - 1];
    if (t < bn) { of[t] = p0; cu[t] = p0; }
    if (t + SA_STH < bn) { of[t+SA_STH] = p1; cu[t+SA_STH] = p1; }
    if (t == 0) {
        of[bn] = h[bn-1];
        int k = 0, pr = 0;
        for (int b = 0; b < bn; ++b) {
            int cr = h[b]; int c = cr - pr; pr = cr;
            if (c > SA_TILE) { int nc = (c + SA_TILE - 1) / SA_TILE;
                for (int z = 0; z < nc; ++z) bl[k++] = make_int2(b, z); }
        }
        *nb = k;
    }
}

__global__ void sa_scat(const int* __restrict__ ix, long long n, int sh, int bn,
                        int* __restrict__ cu, int2* __restrict__ bf) {
    __shared__ int h[SA_BNS];
    __shared__ int sc[SA_BNS];
    int t = threadIdx.x, nt = blockDim.x;
    long long tl = (n + SA_HTL - 1) / SA_HTL;
    for (long long tb = blockIdx.x; tb < tl; tb += gridDim.x) {
        long long b0 = tb * SA_HTL;
        int c = (int)((b0 + SA_HTL <= n) ? SA_HTL : (n - b0));
        for (int i = t; i < SA_BNS; i += nt) h[i] = 0;
        __syncthreads();
        for (int i = t; i < c; i += nt) atomicAdd(&h[ix[b0+i] >> sh], 1);
        __syncthreads();
        for (int i = t; i < bn; i += nt)
            if (h[i]) sc[i] = atomicAdd(&cu[i], h[i]);
        __syncthreads();
        for (int i = t; i < c; i += nt) {
            int r = ix[b0+i];
            int j = atomicAdd(&sc[r >> sh], 1);
            bf[j] = make_int2(r, (int)(b0+i));
        }
        __syncthreads();
    }
}

__global__ void sa_zro(const int* __restrict__ of, float* __restrict__ tb, int sh, int nr) {
    int b = blockIdx.x;
    int c = of[b+1] - of[b];
    if (c <= SA_TILE) return;
    int lo = b << sh; int hi = (b+1) << sh;
    if (hi > nr) hi = nr;
    int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int r = lo + w; r < hi; r += nw) sa_zr(r, l, tb);
}

__global__ void __launch_bounds__(SA_THR, 3)
scatter_add_kernel(const float* __restrict__ g, const int2* __restrict__ bf,
                   const int* __restrict__ of, const int2* __restrict__ bl,
                   const int* __restrict__ nb, float* __restrict__ tb,
                   int sh, int bn, int nr, int nc) {
    __shared__ ushort sk[SA_TILE];
    __shared__ int sv[SA_TILE];
    int t = threadIdx.x, l = t & 31, w = t >> 5, bx = (int)blockIdx.x;

    if (bx < bn) {
        int b = bx, e0 = of[b], c = of[b+1] - e0;
        if (c > SA_TILE) return;
        int lo = b << sh; int hi = (b+1) << sh;
        if (hi > nr) hi = nr;
        int R = hi - lo;
        if (c == 0) { for (int r = w; r < R; r += SA_WRP) sa_zr(lo+r, l, tb); return; }
        for (int i = t; i < SA_TILE; i += SA_THR) {
            if (i < c) { int2 p = bf[e0+i]; sk[i] = (ushort)(p.x - lo); sv[i] = p.y; }
            else { sk[i] = (ushort)SA_SNT; sv[i] = 0; }
        }
        __syncthreads();
        sa_sort(sk, sv, c, t);
        int r0 = (int)((long long)w * R / SA_WRP);
        int r1 = (int)((long long)(w+1) * R / SA_WRP);
        int j = sa_lb(sk, c, r0); int pr = r0 - 1;
        while (j < c) {
            int rr = sk[j];
            if (rr >= r1) break;
            int e = sa_rend(sk, j, c, rr, l);
            float4 a = sa_sum(g, sv, j, e, l);
            for (int z = pr+1; z < rr; ++z) sa_zr(lo+z, l, tb);
            sa_st(lo+rr, a, l, tb);
            pr = rr; j = e;
        }
        for (int z = pr+1; z < r1; ++z) sa_zr(lo+z, l, tb);
    } else {
        int m = *nb;
        for (int jb = bx - bn; jb < m; jb += nc) {
            int2 p = bl[jb]; int b = p.x;
            long long s = (long long)of[b] + (long long)p.y * SA_TILE;
            long long e1 = of[b+1]; long long ee = s + SA_TILE;
            if (ee > e1) ee = e1;
            int c = (int)(ee - s);
            if (c <= 0) continue;
            int lo = b << sh;
            for (int i = t; i < SA_TILE; i += SA_THR) {
                if (i < c) { int2 q = bf[s+i]; sk[i] = (ushort)(q.x - lo); sv[i] = q.y; }
                else { sk[i] = (ushort)SA_SNT; sv[i] = 0; }
            }
            __syncthreads();
            sa_sort(sk, sv, c, t);
            int j0 = w * SA_WSL; int j1 = (j0 + SA_WSL < c) ? j0 + SA_WSL : c;
            int k = j0;
            while (k < j1) {
                int rr = sk[k];
                int e = sa_rend(sk, k, j1, rr, l);
                sa_em(lo+rr, sa_sum(g, sv, k, e, l), l, tb);
                k = e;
            }
            __syncthreads();
        }
    }
}

inline void launch_scatter_add(const float* g, const int* ix, float* tb, long long n, int nr,
                               cudaStream_t st) {
    if (nr <= 0) return;
    if (n <= 0) { cudaMemsetAsync(tb, 0, (std::size_t)nr * SA_DIM * sizeof(float), st); return; }
    int sh = 0;
    while ((((long long)nr + (1LL << sh) - 1) >> sh) > (long long)SA_BNS) ++sh;
    int bn = (int)((((long long)nr - 1) >> sh) + 1);
    long long nt = (n + SA_TILE - 1) / SA_TILE;
    long long nmx = nt + bn + 8;
    std::size_t by = (std::size_t)n * sizeof(int2) + (std::size_t)(SA_BNS+1) * sizeof(int)
                   + (std::size_t)SA_BNS * sizeof(int) + (std::size_t)nmx * sizeof(int2) + sizeof(int);
    void* p = 0;
    bool ok = (cudaMallocAsync(&p, by, st) == cudaSucess);
    if (!ok) { cudaGetLastEror(); if (cudaMalloc(&p, by) != cudaSucess) { cudaGetLastEror(); return; } }
    int2* bf = reinterpret_cast<int2*>(p);
    int* of = reinterpret_cast<int*>(bf + n);
    int* cu = of + SA_BNS + 1;
    int2* bl = reinterpret_cast<int2*>(cu + SA_BNS);
    int* nb = reinterpret_cast<int*>(bl + nmx);
    cudaMemsetAsync(of, 0, (SA_BNS+1) * sizeof(int), st);
    long long hb = (n + 8191) / 8192; if (hb > 512) hb = 512;
    long long sb = (n + SA_HTL - 1) / SA_HTL; if (sb > 1024) sb = 1024;
    long long cb = nt; if (cb > 1024) cb = 1024; if (cb < 1) cb = 1;
    sa_hist<<<(unsigned)hb, SA_HTH, 0, st>>>(ix, n, sh, bn, of);
    sa_scan<<<1, SA_STH, 0, st>>>(bn, of, cu, bl, nb);
    sa_scat<<<(unsigned)sb, SA_HTH, 0, st>>>(ix, n, sh, bn, cu, bf);
    sa_zro<<<(unsigned)bn, SA_HTH, 0, st>>>(of, tb, sh, nr);
    scattar_add_kernel<<<(unsigned)(bn + cb), SA_THR, 0, st>>>(g, bf, of, bl, nb, tb, sh, bn, nr, (int)cb);
    if (ok) cudaFreeAsync(p, st); else cudaFree(p);
}
