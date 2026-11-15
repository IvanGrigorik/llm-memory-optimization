// FP16 x FP16 -> FP32 GEMM on tensor cores. Only this file is editable.
// Round 10 (built on round 7): unchanged 128x128x32 tile, 256 threads, two blocks per
// SM, 3-stage cp.async ring, XOR-swizzled padding-free shared, bounds-free interior
// k-loop.
//  - Producer-consumer conflicts: the block-wide __syncthreads at the top of the loop is
//    replaced by a split barrier. Each thread, right after its last ldmatrix of the
//    iteration (all shared reads of the current buffer done) and after
//    cp.async.wait_group 1, does bar.arrive; the slice-1 mma (16 mma per warp) then runs
//    while the other warps arrive, and the next iteration opens with bar.sync. The
//    wait_group happens before the arrive, so cross-thread cp.async visibility is
//    preserved, and a threadfence_block before the arrive orders the shared reads ahead
//    of the buffer's reuse. The next stage's 4 cp.async are still issued between the
//    slice-0 ldmatrix and the mma.
//  - Missing reuse: the stage ring is unrolled 3x with compile-time buffer indices, so
//    every shared base offset is an immediate and each loaded fragment feeds its full
//    mma set; the 128x128 tile keeps each A/B panel fetched once per block.
// Ragged K/N, partial tiles or unaligned pointers keep the bounds-checked cp.async path
// with plain __syncthreads, and non-multiple-of-8 shapes fall back to the synchronous
// scalar fill. The epilogue bounds-checks every row and column of C.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_tile {
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int WARPS_M = 2, WARPS_N = 4;
constexpr int THREADS = WARPS_M * WARPS_N * 32;  // 256
constexpr int WM = BM / WARPS_M;                 // 64 rows per warp
constexpr int WN = BN / WARPS_N;                 // 32 cols per warp
constexpr int MI = WM / 16;                      // 4 m16 tiles per warp
constexpr int NJ = WN / 8;                       // 4 n8 tiles per warp
constexpr int STAGES = 3;
constexpr int KCH = BK / 8;                      // 4 k chunks of 8 halves
constexpr int NCH = BN / 8;                      // 16 n chunks of 8 halves
constexpr int ASZ = BM * BK;                     // halves per A stage (8 KB)
constexpr int BSZ = BK * BN;                     // halves per B stage (8 KB)
constexpr int SMEM_BYTES = STAGES * (ASZ + BSZ) * static_cast<int>(sizeof(__half));
constexpr int BLOCKS_PER_SM = 2;

// A stage is [m][k] (32 halves per row); the 16-byte chunk index is XOR swizzled
// by (m>>1)&3 so one ldmatrix wavefront's 8 rows cover all bank groups once.
__device__ __forceinline__ int a_off(int m, int kc) {
    return m * BK + ((kc ^ ((m >> 1) & 3)) << 3);
}

// B stage is [k][n] (128 halves per row); the chunk index is XOR swizzled by k&7.
__device__ __forceinline__ int b_off(int k, int nc) {
    return k * BN + ((nc ^ (k & 7)) << 3);
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16-byte async copy with a source-size operand: src_size == 0 zero-fills, so an
// out-of-range chunk never reads outside the tensor.
__device__ __forceinline__ void cp_async16_sz(uint32_t dst, const void* src, int src_size) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::
                 "r"(dst), "l"(src), "r"(src_size));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                 "r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Split block barrier: arrive (non blocking) after the last shared read of a stage,
// sync at the top of the next iteration so the wait overlaps the slice-1 mma.
__device__ __forceinline__ void bar_arrive() {
    asm volatile("bar.arrive 0, %0;\n" ::
                 "r"(static_cast<unsigned>(THREADS)) : "memory");
}

__device__ __forceinline__ void bar_sync() {
    asm volatile("bar.sync 0, %0;\n" ::
                 "r"(static_cast<unsigned>(THREADS)) : "memory");
}

// x4 non-transposed: four 8x8 tiles, one row address per lane.
__device__ __forceinline__ void ldm_x4(uint32_t* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldm_x4_t(uint32_t* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Streaming store: C is written once and never re-read, keep it out of L2's way.
__device__ __forceinline__ void st_cs2(float* p, float x, float y) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(x), "f"(y) : "memory");
}

// One kk=16 slice worth of fragments (A: 4 m16k16 fragments, B: 2 x4 pairs).
struct FragA { uint32_t r[MI][4]; };
struct FragB { uint32_t r[NJ / 2][4]; };

__device__ __forceinline__ void load_a(FragA& f, const __half* As, int arow, int kc_a, int kchunk) {
    #pragma unroll
    for (int i = 0; i < MI; ++i) ldm_x4(f.r[i], As + a_off(arow + i * 16, kchunk + kc_a));
}

__device__ __forceinline__ void load_b(FragB& f, const __half* Bs, int brow, int nbase, int koff) {
    #pragma unroll
    for (int p = 0; p < NJ / 2; ++p) ldm_x4_t(f.r[p], Bs + b_off(koff + brow, nbase + 2 * p));
}

template <int I0, int I1>
__device__ __forceinline__ void mma_rows(float (&acc)[MI][NJ][4], const FragA& a, const FragB& b) {
    #pragma unroll
    for (int i = I0; i < I1; ++i)
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
            mma16816(acc[i][j], a.r[i], b.r[j >> 1] + (j & 1) * 2);
}

// Plain sequential variant for the synchronous scalar fallback path.
__device__ __forceinline__ void mma_stage_seq(const __half* As, const __half* Bs, int arow, int brow,
                                             int kc_a, int nbase, float (&acc)[MI][NJ][4]) {
    FragA a;
    FragB b;
    load_a(a, As, arow, kc_a, 0);
    load_b(b, Bs, brow, nbase, 0);
    mma_rows<0, MI>(acc, a, b);
    load_a(a, As, arow, kc_a, 2);
    load_b(b, Bs, brow, nbase, 16);
    mma_rows<0, MI>(acc, a, b);
}

// Bounds-checked stage load: thread t owns A rows (t>>2) and (t>>2)+64 at chunk t&3,
// and B k rows (t>>4) and (t>>4)+16 at n chunk t&15. Consecutive threads read
// consecutive 16-byte chunks of one row, so every request is sector-coalesced.
__device__ __forceinline__ void load_stage_checked(const __half* __restrict__ A, const __half* __restrict__ B,
                                                  __half* As, __half* Bs, int bm, int bn, int k0,
                                                  int M, int N, int K, int tid) {
    #pragma unroll
    for (int e = tid; e < BM * KCH; e += THREADS) {
        const int r = e >> 2, kc = e & 3;
        const int gr = bm + r, gc = k0 + (kc << 3);
        const bool ok = (gr < M) && (gc < K);
        cp_async16_sz(smem_addr(As + a_off(r, kc)),
                      ok ? (A + static_cast<std::size_t>(gr) * K + gc) : A,
                      ok ? 16 : 0);
    }
    #pragma unroll
    for (int e = tid; e < BK * NCH; e += THREADS) {
        const int k = e >> 4, nc = e & 15;
        const int gr = k0 + k, gc = bn + (nc << 3);
        const bool ok = (gr < K) && (gc < N);
        cp_async16_sz(smem_addr(Bs + b_off(k, nc)),
                      ok ? (B + static_cast<std::size_t>(gr) * N + gc) : B,
                      ok ? 16 : 0);
    }
}
}  // namespace gemm_tile

__global__ void __launch_bounds__(gemm_tile::THREADS, gemm_tile::BLOCKS_PER_SM)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
            int M, int N, int K) {
    using namespace gemm_tile;
    extern __shared__ __align__(128) char smem[];
    __half* As = reinterpret_cast<__half*>(smem);
    __half* Bs = As + STAGES * ASZ;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;
    const int m0 = wm * WM, n0 = wn * WN;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    // Fragment addressing is warp/lane constant: hoisted out of the k-loop.
    const int arow = m0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int brow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int kc_a = lane >> 4;                 // k chunk 0 or 1
    const int nbase = (n0 >> 3) + (lane >> 4);  // n chunk 0 or 1

    float acc[MI][NJ][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
            #pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

    // 16-byte cp.async needs 16-byte aligned rows: K and N multiples of 8 plus
    // aligned base pointers. Otherwise fall back to scalar fills.
    const bool fast = ((K & 7) == 0) && ((N & 7) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(A) & 15u) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(B) & 15u) == 0);
    // Fully interior block: every K stage is complete and the tile is inside M and
    // N, so the load path needs no bounds check at all.
    const bool interior = fast && ((K & (BK - 1)) == 0) && (bm + BM <= M) && (bn + BN <= N);

    if (interior) {
        const int ar = tid >> 2, akc = tid & 3;      // A rows ar, ar+64 ; chunk akc
        const int bk = tid >> 4, bnc = tid & 15;     // B k rows bk, bk+16 ; chunk bnc
        const uint32_t ao0 = static_cast<uint32_t>(a_off(ar, akc) * 2);
        const uint32_t ao1 = static_cast<uint32_t>(a_off(ar + 64, akc) * 2);
        const uint32_t bo0 = static_cast<uint32_t>(b_off(bk, bnc) * 2);
        const uint32_t bo1 = static_cast<uint32_t>(b_off(bk + 16, bnc) * 2);
        const uint32_t smA = smem_addr(As), smB = smem_addr(Bs);
        // A columns are the k index; B columns carry the block's n offset.
        const __half* ap0 = A + static_cast<std::size_t>(bm + ar) * K + akc * 8;
        const __half* bp0 = B + static_cast<std::size_t>(bk) * N + bn + bnc * 8;

        auto issue = [&](int buf, const __half* ap, const __half* bp) {
            const uint32_t sa = smA + static_cast<uint32_t>(buf) * (ASZ * 2);
            const uint32_t sb = smB + static_cast<uint32_t>(buf) * (BSZ * 2);
            cp_async16(sa + ao0, ap);
            cp_async16(sa + ao1, ap + static_cast<std::size_t>(64) * K);
            cp_async16(sb + bo0, bp);
            cp_async16(sb + bo1, bp + static_cast<std::size_t>(16) * N);
        };

        const int niter = K / BK;
        const std::size_t kstep = static_cast<std::size_t>(BK) * N;
        const std::size_t astep = static_cast<std::size_t>(BK);

        issue(0, ap0, bp0);
        ap0 += astep; bp0 += kstep;
        cp_commit();
        if (niter > 1) {
            issue(1, ap0, bp0);
            ap0 += astep; bp0 += kstep;
        }
        cp_commit();

        // 3-way unrolled ring: buffer indices are compile-time, and the barrier is split
        // so the wait for the other warps overlaps the slice-1 mma.
        int it = 0;
        int stage = 0;
        for (; it + STAGES <= niter; it += STAGES) {
            #pragma unroll
            for (int u = 0; u < STAGES; ++u) {
                const __half* Asx = As + stage * ASZ;
                const __half* Bsx = Bs + stage * BSZ;
                bar_sync();
                FragA a0;
                FragB b0;
                load_a(a0, Asx, arow, kc_a, 0);
                load_b(b0, Bsx, brow, nbase, 0);
                if (it + u + 2 < niter) {
                    int nxt = stage + 2;
                    if (nxt >= STAGES) nxt -= STAGES;
                    issue(nxt, ap0, bp0);
                    ap0 += astep; bp0 += kstep;
                }
                cp_commit();
                FragA a1;
                FragB b1;
                mma_rows<0, 2>(acc, a0, b0);
                load_a(a1, Asx, arow, kc_a, 2);
                mma_rows<2, MI>(acc, a0, b0);
                load_b(b1, Bsx, brow, nbase, 16);
                cp_wait1();       // stage+1 copies landed for this thread ...
                __threadfence_block();
                bar_arrive();     // ... shared reads done: signal, keep computing
                mma_rows<0, MI>(acc, a1, b1);
                stage = (stage + 1 == STAGES) ? 0 : stage + 1;
            }
        }
        for (; it < niter; ++it) {
            bar_sync();
            const __half* Asx = As + stage * ASZ;
            const __half* Bsx = Bs + stage * BSZ;
            FragA a0;
            FragB b0;
            load_a(a0, Asx, arow, kc_a, 0);
            load_b(b0, Bsx, brow, nbase, 0);
            cp_commit();
            FragA a1;
            FragB b1;
            mma_rows<0, 2>(acc, a0, b0);
            load_a(a1, Asx, arow, kc_a, 2);
            mma_rows<2, MI>(acc, a0, b0);
            load_b(b1, Bsx, brow, nbase, 16);
            cp_wait1();
            __threadfence_block();
            bar_arrive();
            mma_rows<0, MI>(acc, a1, b1);
            stage = (stage + 1 == STAGES) ? 0 : stage + 1;
        }
        cp_wait0();
    } else if (fast) {
        load_stage_checked(A, B, As, Bs, bm, bn, 0, M, N, K, tid);
        cp_commit();
        load_stage_checked(A, B, As + ASZ, Bs + BSZ, bm, bn, BK, M, N, K, tid);
        cp_commit();

        int stage = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            cp_wait1();
            __syncthreads();
            const __half* Asx = As + stage * ASZ;
            const __half* Bsx = Bs + stage * BSZ;
            FragA a0;
            FragB b0;
            load_a(a0, Asx, arow, kc_a, 0);
            load_b(b0, Bsx, brow, nbase, 0);
            int nxt = stage + STAGES - 1;
            if (nxt >= STAGES) nxt -= STAGES;
            load_stage_checked(A, B, As + nxt * ASZ, Bs + nxt * BSZ, bm, bn,
                               k0 + (STAGES - 1) * BK, M, N, K, tid);
            cp_commit();
            FragA a1;
            FragB b1;
            mma_rows<0, 2>(acc, a0, b0);
            load_a(a1, Asx, arow, kc_a, 2);
            mma_rows<2, MI>(acc, a0, b0);
            load_b(b1, Bsx, brow, nbase, 16);
            mma_rows<0, MI>(acc, a1, b1);
            if (++stage == STAGES) stage = 0;
        }
        cp_wait0();
    } else {
        const __half zero = __float2half(0.0f);
        for (int k0 = 0; k0 < K; k0 += BK) {
            __syncthreads();
            for (int e = tid; e < BM * BK; e += THREADS) {
                const int r = e / BK, c = e % BK, gr = bm + r, gc = k0 + c;
                As[a_off(r, c >> 3) + (c & 7)] =
                    (gr < M && gc < K) ? A[static_cast<std::size_t>(gr) * K + gc] : zero;
            }
            for (int e = tid; e < BK * BN; e += THREADS) {
                const int k = e / BN, n = e % BN, gr = k0 + k, gc = bn + n;
                Bs[b_off(k, n >> 3) + (n & 7)] =
                    (gr < K && gc < N) ? B[static_cast<std::size_t>(gr) * N + gc] : zero;
            }
            __syncthreads();
            mma_stage_seq(As, Bs, arow, brow, kc_a, nbase, acc);
        }
    }

    // Direct register -> global epilogue. Thread t owns C rows (lane/4, lane/4+8)
    // and the 2 adjacent columns (lane%4)*2 of every 16x8 fragment. Row and column
    // are bounds-checked, so partial tiles write each element exactly once.
    const int rl = lane >> 2;
    const int cl = (lane & 3) << 1;
    const bool cvec = ((N & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(C) & 7u) == 0);
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int r0 = bm + m0 + i * 16;
        const int ra = r0 + rl, rb = ra + 8;
        const bool ok_a = ra < M, ok_b = rb < M;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int ca = bn + n0 + j * 8 + cl;
            if (cvec && ca + 1 < N) {
                if (ok_a)
                    st_cs2(C + static_cast<std::size_t>(ra) * N + ca, acc[i][j][0], acc[i][j][1]);
                if (ok_b)
                    st_cs2(C + static_cast<std::size_t>(rb) * N + ca, acc[i][j][2], acc[i][j][3]);
            } else {
                if (ok_a) {
                    if (ca < N) C[static_cast<std::size_t>(ra) * N + ca] = acc[i][j][0];
                    if (ca + 1 < N) C[static_cast<std::size_t>(ra) * N + ca + 1] = acc[i][j][1];
                }
                if (ok_b) {
                    if (ca < N) C[static_cast<std::size_t>(rb) * N + ca] = acc[i][j][2];
                    if (ca + 1 < N) C[static_cast<std::size_t>(rb) * N + ca + 1] = acc[i][j][3];
                }
            }
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    using namespace gemm_tile;
    static bool smem_ready = false;
    if (!smem_ready) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        smem_ready = true;
    }
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, 1);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C, M, N, K);
}
