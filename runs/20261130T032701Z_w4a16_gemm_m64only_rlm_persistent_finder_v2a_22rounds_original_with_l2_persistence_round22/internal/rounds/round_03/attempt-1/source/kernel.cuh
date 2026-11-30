
// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 3: 20-warp blocks, one 16x16 tile per warp, column-contiguous weight layout and a
// 4-k-step weight-load software pipeline:
//   * prepare_w4a16_weights packs packed_w[((c*G16 + g16)*2 + p)] (nibble-pair interleave
//     unchanged, only the outer index becomes column-major in k), so one column owns
//     2048 contiguous bytes and a uint4 covers two consecutive k16 steps of that column.
//   * main kernel: 640 threads (20 warps), __launch_bounds__(640,1); block still 32 rows x
//     160 columns; warp w -> rh = w>=10, cg = w-10*rh covers rows 16*rh..+15 and columns
//     16*cg..+15 (1 m-tile x 2 n-tiles, 2 mma per k-step).
//   * weights: one 16 B __ldg per lane per 2 k-steps, issued 4 k-steps (2 iterations)
//     before use through a 4-deep uint4 ring (wA/wB/wC/wD).
//   * x staging: 512 of the 640 threads copy one 16 B chunk per stage, 3-stage cp.async.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (10 cg x 16)
constexpr int NTHREAD = 640;                // 20 warps
constexpr int STAGES  = 3;                  // cp.async pipeline depth for x
constexpr int XS      = 136;                // padded shared row stride (halves)
constexpr int KBUF    = 128;                // k per pipeline stage
constexpr int SBYTES  = BM * XS * 2;        // 8704 bytes per stage

// ---------------------------------------------------------------- repack (untimed)

// One thread per (c, g16).  threadIdx.x walks g16 (consecutive 8 B stores of one column),
// blockIdx.x walks the column, so both the read and the write are coalesced.
__global__ void repack_w_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w,
                                int n, int nw, int g16t) {
    const int c = blockIdx.x;
    if (c >= n) return;
    const int g16 = blockIdx.y * blockDim.x + threadIdx.x;
    if (g16 >= g16t) return;
    const unsigned int* src = qweight + (std::size_t)c * nw + 2 * g16;
    const unsigned int w0 = __ldg(src);      // k = 16*g16 + 0..7
    const unsigned int w1 = __ldg(src + 1);  // k = 16*g16 + 8..15
    unsigned int o0 = 0u, o1 = 0u;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const unsigned int sh = (t & 1) ? (16u + 4u * (unsigned int)(t >> 1)) : (4u * (unsigned int)(t >> 1));
        o0 |= ((w0 >> (4 * t)) & 15u) << sh;
        o1 |= ((w1 >> (4 * t)) & 15u) << sh;
    }
    // column-contiguous: uint2 index == c*G16 + g16
    reinterpret_cast<uint2*>(packed_w)[(std::size_t)c * g16t + g16] = make_uint2(o0, o1);
}

__global__ void repack_s_kernel(const __half* __restrict__ scales, __half* __restrict__ packed_s, int n, int ng) {
    const int c  = blockIdx.y;
    const int gg = blockIdx.x * blockDim.x + threadIdx.x;
    if (gg >= ng) return;
    packed_s[(std::size_t)gg * n + c] = scales[(std::size_t)c * ng + gg];
}

// ---------------------------------------------------------------- ptx helpers

__device__ __forceinline__ unsigned int smem_u32(const void* p) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(unsigned int dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// word >> 4m  ->  half2(w[2m], w[2m+1]) with the -8 of the int4 decode folded into the sub.
__device__ __forceinline__ unsigned int deq_pair(unsigned int v) {
    unsigned int h, r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(v), "r"(0x000F000Fu), "r"(0x64006400u));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0x64086408u));  // half2(1032,1032)
    return r;
}

__device__ __forceinline__ void ldm_x4(unsigned int (&a)[4], unsigned int addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// one k16 step: A fragment from shared, both n-tiles dequantised from preloaded words, 2 mma
__device__ __forceinline__ void kstep(float (&gacc)[2][4], unsigned int p0, unsigned int p1,
                                      unsigned int r0, unsigned int r1, unsigned int aaddr, int m) {
    unsigned int a[4];
    unsigned int b0[2], b1[2];
    ldm_x4(a, aaddr);
    b0[0] = deq_pair(p0 >> (4 * m));
    b0[1] = deq_pair(p1 >> (4 * m));
    b1[0] = deq_pair(r0 >> (4 * m));
    b1[1] = deq_pair(r1 >> (4 * m));
    mma16816(gacc[0], a, b0);
    mma16816(gacc[1], a, b1);
}

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NTHREAD, 1) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int n, int k) {
    __shared__ __align__(16) __half xs[STAGES][BM][XS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gr   = lane >> 2;   // 0..7  : mma row / B-fragment column
    const int m    = lane & 3;    // 0..3  : mma k-pair index

    const int rh = (warp >= 10) ? 1 : 0;
    const int cg = warp - 10 * rh;

    const int rowB    = blockIdx.y * BM;
    const int row0    = rowB + 16 * rh;              // this warp's first row
    const int colBase = blockIdx.x * CT + 16 * cg;   // this warp's first column
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + 16 <= n);
    const int  csb = okW ? colBase : 0;              // safe column base for predicated warps

    // ---- x staging: threads 0..511 copy one 16 B chunk each per stage (32 rows x 128 halves)
    const bool stager = (tid < 512);
    const int  r0 = tid >> 4;          // 0..31
    const int  j0 = (tid & 15) * 8;    // 0..120
    const __half* pa = x + (std::size_t)(rowB + r0) * k + j0;
    const unsigned int da = smem_u32(&xs[0][r0][j0]);

    // ---- ldmatrix addresses (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(&xs[0][16 * rh + lrow][lcol]);

    // ---- weights: one uint4 == two consecutive k16 steps of one column
    const int G16 = k / 16;
    const int nch = k / 128;
    const uint4* wq[2];
    wq[0] = reinterpret_cast<const uint4*>(packed_w + (std::size_t)(csb + gr) * (2 * G16));
    wq[1] = wq[0] + (std::size_t)4 * G16;   // 8 columns further

    float acc[2][4], gacc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[nt][i] = 0.f; gacc[nt][i] = 0.f; }

    // ---- prologue: fill STAGES-1 chunks
    int wbi = STAGES - 1;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (stager) cp_async16(da + s * SBYTES, pa + (std::size_t)s * KBUF);
        cp_commit();
    }

    // ---- weight pipeline: preload step-pairs u=0 and u=1
    uint4 wA[2], wB[2], wC[2], wD[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) { wA[nt] = __ldg(wq[nt]); wB[nt] = __ldg(wq[nt] + 1); }

    int buf = 0;
#pragma unroll 1
    for (int gg = 0; gg < nch; ++gg) {
        cp_wait<STAGES - 2>();   // chunk gg has landed
        __syncthreads();         // buffer of chunk gg-1 is now free
        if (gg + STAGES - 1 < nch && stager) cp_async16(da + wbi * SBYTES, pa + (std::size_t)(gg + STAGES - 1) * KBUF);
        cp_commit();

        const int  u    = 4 * gg;
        const bool more = (gg + 1 < nch);
        const int  un4  = more ? u + 4 : u;      // stay in bounds on the last chunk (result unused)
        const int  un5  = more ? u + 5 : u + 1;
        const unsigned int abo = ab + (unsigned int)(buf * SBYTES);

        // fp32 scale for this 128-k group (half2 covers columns 2m, 2m+1)
        float sx[2], sy[2];
        {
            const std::size_t so = (std::size_t)gg * ns + csb + 2 * m;
            const float2 f0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so)));
            const float2 f1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so + 8)));
            sx[0] = f0.x; sy[0] = f0.y; sx[1] = f1.x; sy[1] = f1.y;
        }

        // k-steps 0,1 from wA ; prefetch pair u+2 (used 4 k-steps later)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) wC[nt] = __ldg(wq[nt] + u + 2);
        kstep(gacc, wA[0].x, wA[0].y, wA[1].x, wA[1].y, abo + 0, m);
        kstep(gacc, wA[0].z, wA[0].w, wA[1].z, wA[1].w, abo + 32, m);

        // k-steps 2,3 from wB ; prefetch pair u+3
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) wD[nt] = __ldg(wq[nt] + u + 3);
        kstep(gacc, wB[0].x, wB[0].y, wB[1].x, wB[1].y, abo + 64, m);
        kstep(gacc, wB[0].z, wB[0].w, wB[1].z, wB[1].w, abo + 96, m);

        // k-steps 4,5 from wC ; refill wA with the next chunk's first pair
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) wA[nt] = __ldg(wq[nt] + un4);
        kstep(gacc, wC[0].x, wC[0].y, wC[1].x, wC[1].y, abo + 128, m);
        kstep(gacc, wC[0].z, wC[0].w, wC[1].z, wC[1].w, abo + 160, m);

        // k-steps 6,7 from wD ; refill wB with the next chunk's second pair
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) wB[nt] = __ldg(wq[nt] + un5);
        kstep(gacc, wD[0].x, wD[0].y, wD[1].x, wD[1].y, abo + 192, m);
        kstep(gacc, wD[0].z, wD[0].w, wD[1].z, wD[1].w, abo + 224, m);

        // fold the 128-k group with its fp32 scale
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[nt][0] = fmaf(sx[nt], gacc[nt][0], acc[nt][0]);
            acc[nt][1] = fmaf(sy[nt], gacc[nt][1], acc[nt][1]);
            acc[nt][2] = fmaf(sx[nt], gacc[nt][2], acc[nt][2]);
            acc[nt][3] = fmaf(sy[nt], gacc[nt][3], acc[nt][3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) gacc[nt][i] = 0.f;
        }

        buf = (buf + 1 == STAGES) ? 0 : buf + 1;
        wbi = (wbi + 1 == STAGES) ? 0 : wbi + 1;
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns 2m, 2m+1
    if (okW) {
        const std::size_t r_lo = (std::size_t)(row0 + gr) * ns;
        const std::size_t r_hi = (std::size_t)(row0 + gr + 8) * ns;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const std::size_t cc = (std::size_t)(colBase + 8 * nt + 2 * m);
            *reinterpret_cast<__half2*>(y + r_lo + cc) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<__half2*>(y + r_hi + cc) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
        }
    }
}

}  // namespace w4g

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int g16 = k / 16;
    const int nw  = k / 8;
    const int ng  = k / W4_GROUP;
    const dim3 gw(n, (g16 + 127) / 128);
    w4g::repack_w_kernel<<<gw, 128, 0, stream>>>(qweight, packed_w, n, nw, g16);
    const dim3 gs((ng + 63) / 64, n);
    w4g::repack_s_kernel<<<gs, 64, 0, stream>>>(scales, packed_s, n, ng);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + w4g::CT - 1) / w4g::CT, 64 / w4g::BM);
    w4g::w4a16_gemm_kernel<<<grid, w4g::NTHREAD, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    (void)m;
}
