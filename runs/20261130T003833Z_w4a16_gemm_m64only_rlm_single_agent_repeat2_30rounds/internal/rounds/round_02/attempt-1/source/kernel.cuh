
// W4A16 GEMM for m=64, n=11008, k=4096.  Tensor cores + 4-stage cp.async pipeline.
// One warp owns one m16 tile (64 rows / 4 warps) x all 80 columns of the block.
// Weights are decoded nibble->fp16(int) in shared memory; the per-128 fp16 scale is
// applied at group boundaries in fp32, so no precision is lost to fp16 weight scaling.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int BM = 64;         // all rows in one block
constexpr int BN = 80;         // columns per block -> 138 blocks for n=11008
constexpr int BK = 64;         // k per pipeline stage
constexpr int STAGES = 4;
constexpr int NTHREADS = 128;  // 4 warps
constexpr int A_STRIDE = 72;   // 64 + 8 halves pad (9 x 16B -> conflict free ldmatrix)
constexpr int W_STRIDE = 72;
constexpr int A_TILE = BM * A_STRIDE;   // 4608 halves
constexpr int W_TILE = BN * W_STRIDE;   // 5760 halves
constexpr int NTILES = BN / 8;          // 10 n8 tiles
constexpr int SMEM_HALVES = STAGES * (A_TILE + W_TILE) + 32 * BN;
constexpr int SMEM_BYTES = SMEM_HALVES * 2;
constexpr int B_PAIR_STRIDE = 16 * W_STRIDE * 2;  // bytes between n-tile pairs

__device__ __forceinline__ uint32_t sm_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldm_x4(uint32_t addr, uint32_t* d) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}

// Both operands are stored [row][k] with the k dimension contiguous, so plain
// ldmatrix (no .trans) already produces the fragments mma.m16n8k16 expects.
__device__ __forceinline__ void ldm_x4_nt(uint32_t addr, uint32_t* d) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// stage a k-tile of x: 64 rows x 64 halves, 16B per cp.async
__device__ __forceinline__ void issue_a(__half* dst, const __half* __restrict__ x, int m, int k,
                                        int step, int tid) {
    const int row0 = tid >> 3;
    const int ch = tid & 7;
    const int koff = step * BK + ch * 8;
    const bool kok = (koff < k);
    const int nb = kok ? (((k - koff) < 8 ? (k - koff) : 8) * 2) : 0;
    const int kc = kok ? koff : 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int row = row0 + 16 * c;
        const bool rok = (row < m);
        const uint32_t d = sm_addr(dst + row * A_STRIDE + ch * 8);
        const __half* s = x + (std::size_t)(rok ? row : 0) * k + kc;
        const int sz = rok ? nb : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(sz));
    }
}

// prefetch 5 packed weight words (one k-word of one column each) into registers
__device__ __forceinline__ void load_w(const unsigned int* __restrict__ pw, int n0, int n, int kw,
                                       int step, int tid, unsigned int* dst) {
    const int row0 = tid >> 3;
    const int wo = tid & 7;
    const int base = step * (BK / 8) + wo;
    const bool wok = (base < kw);
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int col = n0 + row0 + 16 * c;
        dst[c] = (wok && col < n) ? pw[(std::size_t)col * kw + base] : 0u;
    }
}

// decode 5 packed words (5 x 8 nibbles) into the fp16 weight tile
__device__ __forceinline__ void decode_w(__half* dst, int tid, const unsigned int* src) {
    const int row0 = tid >> 3;
    const int wo = tid & 7;
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const unsigned int w = src[c];
        uint4 out;
        unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v0 = (int)(w << (28 - 8 * j)) >> 28;  // sign extended int4
            const int v1 = (int)(w << (24 - 8 * j)) >> 28;
            __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
            o[j] = *reinterpret_cast<unsigned int*>(&h2);
        }
        const int row = row0 + 16 * c;
        *reinterpret_cast<uint4*>(dst + row * W_STRIDE + wo * 8) = out;
    }
}

__global__ void pack_scales_kernel(const __half* __restrict__ scales, __half* __restrict__ packed_s,
                                   int n, int ng) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * ng) return;
    const int c = idx / ng;
    const int g = idx - c * ng;
    packed_s[(std::size_t)g * n + c] = scales[idx];
}

}  // namespace w4

__global__ void __launch_bounds__(w4::NTHREADS, 1)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                  const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k) {
    extern __shared__ __half smem[];
    __half* As = smem;
    __half* Ws = As + w4::STAGES * w4::A_TILE;
    __half* Ss = Ws + w4::STAGES * w4::W_TILE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * w4::BN;
    const int ng = k / W4_GROUP;
    const int kw = k / 8;
    const int num_k = (k + w4::BK - 1) / w4::BK;

    // per-block scale tile: Ss[g][col]
    for (int g = 0; g < 32; ++g) {
        if (tid < w4::BN) {
            const int col = n0 + tid;
            Ss[g * w4::BN + tid] = (g < ng && col < n) ? ps[(std::size_t)g * n + col] : __ushort_as_half((unsigned short)0);
        }
    }

    unsigned int wreg[2][5];
    w4::load_w(pw, n0, n, kw, 0, tid, wreg[0]);
    w4::load_w(pw, n0, n, kw, 1, tid, wreg[1]);
    w4::decode_w(Ws, tid, wreg[0]);
    for (int s = 0; s < w4::STAGES - 1; ++s) {
        if (s < num_k) w4::issue_a(As + s * w4::A_TILE, x, m, k, s, tid);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    float accR[w4::NTILES][4];
    float accG[w4::NTILES][4];
#pragma unroll
    for (int i = 0; i < w4::NTILES; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { accR[i][j] = 0.f; accG[i][j] = 0.f; }

    const uint32_t aBase = w4::sm_addr(As + (16 * warp + (lane & 15)) * w4::A_STRIDE + (lane >> 4) * 8);
    const uint32_t bBase = w4::sm_addr(Ws + ((lane & 7) + 8 * (lane >> 4)) * w4::W_STRIDE + 8 * ((lane >> 3) & 1));

    uint32_t afrag[2][4];
    uint32_t bfrag[2][5][4];

    for (int i = 0; i < num_k; ++i) {
        const int s = i % w4::STAGES;
        asm volatile("cp.async.wait_group 2;\n" ::);
        __syncthreads();

        if (i + 1 < num_k) {
            w4::decode_w(Ws + ((i + 1) % w4::STAGES) * w4::W_TILE, tid, wreg[(i + 1) & 1]);
            if (i + 2 < num_k) w4::load_w(pw, n0, n, kw, i + 2, tid, wreg[i & 1]);
        }
        const int inx = i + w4::STAGES - 1;
        if (inx < num_k) w4::issue_a(As + (inx % w4::STAGES) * w4::A_TILE, x, m, k, inx, tid);
        asm volatile("cp.async.commit_group;\n" ::);

        const uint32_t aSt = aBase + (uint32_t)s * (w4::A_TILE * 2);
        const uint32_t bSt = bBase + (uint32_t)s * (w4::W_TILE * 2);
        w4::ldm_x4_nt(aSt, afrag[0]);
#pragma unroll
        for (int j = 0; j < 5; ++j) w4::ldm_x4_nt(bSt + j * w4::B_PAIR_STRIDE, bfrag[0][j]);

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int cur = kk & 1;
            if (kk < 3) {
                w4::ldm_x4_nt(aSt + (kk + 1) * 32, afrag[cur ^ 1]);
#pragma unroll
                for (int j = 0; j < 5; ++j) w4::ldm_x4_nt(bSt + (kk + 1) * 32 + j * w4::B_PAIR_STRIDE, bfrag[cur ^ 1][j]);
            }
#pragma unroll
            for (int nt = 0; nt < w4::NTILES; ++nt) {
                const uint32_t* bp = bfrag[cur][nt >> 1];
                const int off = (nt & 1) * 2;
                w4::mma16816(accG[nt], afrag[cur], bp[off], bp[off + 1]);
            }
        }

        if (i & 1) {
            const int g = i >> 1;
#pragma unroll
            for (int nt = 0; nt < w4::NTILES; ++nt) {
                const __half2 sc = *reinterpret_cast<const __half2*>(Ss + g * w4::BN + nt * 8 + 2 * (lane & 3));
                const float2 s2 = __half22float2(sc);
                accR[nt][0] = fmaf(s2.x, accG[nt][0], accR[nt][0]);
                accR[nt][1] = fmaf(s2.y, accG[nt][1], accR[nt][1]);
                accR[nt][2] = fmaf(s2.x, accG[nt][2], accR[nt][2]);
                accR[nt][3] = fmaf(s2.y, accG[nt][3], accR[nt][3]);
                accG[nt][0] = 0.f; accG[nt][1] = 0.f; accG[nt][2] = 0.f; accG[nt][3] = 0.f;
            }
        }
    }

    if (num_k & 1) {
        const int g = num_k >> 1;
#pragma unroll
        for (int nt = 0; nt < w4::NTILES; ++nt) {
            const __half2 sc = *reinterpret_cast<const __half2*>(Ss + g * w4::BN + nt * 8 + 2 * (lane & 3));
            const float2 s2 = __half22float2(sc);
            accR[nt][0] = fmaf(s2.x, accG[nt][0], accR[nt][0]);
            accR[nt][1] = fmaf(s2.y, accG[nt][1], accR[nt][1]);
            accR[nt][2] = fmaf(s2.x, accG[nt][2], accR[nt][2]);
            accR[nt][3] = fmaf(s2.y, accG[nt][3], accR[nt][3]);
        }
    }

    const int row0 = 16 * warp + (lane >> 2);
    const int coloff = 2 * (lane & 3);
#pragma unroll
    for (int nt = 0; nt < w4::NTILES; ++nt) {
        const int col = n0 + nt * 8 + coloff;
        if (col < n) {
            const __half2 v01 = __floats2half2_rn(accR[nt][0], accR[nt][1]);
            const __half2 v23 = __floats2half2_rn(accR[nt][2], accR[nt][3]);
            if (col + 1 < n) {
                if (row0 < m) *reinterpret_cast<__half2*>(y + (std::size_t)row0 * n + col) = v01;
                if (row0 + 8 < m) *reinterpret_cast<__half2*>(y + (std::size_t)(row0 + 8) * n + col) = v23;
            } else {
                if (row0 < m) y[(std::size_t)row0 * n + col] = __low2half(v01);
                if (row0 + 8 < m) y[(std::size_t)(row0 + 8) * n + col] = __low2half(v23);
            }
        }
    }
}


inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    const int ng = k / W4_GROUP;
    const int total = n * ng;
    const int threads = 256;
    w4::pack_scales_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(scales, packed_s, n, ng);
    cudaFuncSetAttribute(::w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, w4::SMEM_BYTES);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + w4::BN - 1) / w4::BN, 1, 1);
    ::w4a16_gemm_kernel<<<grid, w4::NTHREADS, w4::SMEM_BYTES, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
