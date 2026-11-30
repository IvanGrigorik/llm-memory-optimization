
Build on round 7 (the fastest: 2.961 ms). Keep its structure byte-for-byte — tile 128x256x64, STAGES=2 with load-before-compute, chunk-major A (ldm=16), padded B (LDB=264), 512 threads, warp map `wm=warp>>2/wn=warp&3`, warp tile 32x64, split-K=4 grid (4,8,4), epilogue in the dead buffer + atomicAdd, launcher memset, `__launch_bounds__(512)`. Fix **two measured inefficiencies**; change nothing else. Same literal name `gemm_kernel`, same `launch_gemm` signature.

## 1. It still spills: cut the fragment set to 88 registers
The round-7 profile (3.10 ms of kernel time) still shows **12.6 MB of local-memory traffic** and `stall:long_scoreboard` = 8.47 per issued instruction. The SASS shows `LDL`/`STL` on exactly these lines: `__hmma_m16n16k16_ld_a` (LDL R2,[R1+0x14] 1010 samples, LDL R3,[R1+0x8] 851), `__hmma_m16n16k16_ld_b` (LDL 150+140), and 8 `LDL` inside `__hmma_m16n16k16_mma_f32f32`. ptxas is pinned at its 128-register ceiling, so the fragment base addresses get spilled and reloaded for every `ldmatrix`.

Free 8 registers by shrinking the B fragment set from `bf[4]` to `bf[2]` and doing **two column passes** per kk step. `a[2]` is loaded once per kk step and reused by both passes, so the ldmatrix count per kk step stays 6 (2 A + 4 B) while the fragment registers drop from 96 to **88** (a 16 + bf 8 + acc 64):
```cpp
#pragma unroll
for (int kk = 0; kk < BK; kk += 16) {                  // kk is compile-time after unrolling
    wmma::load_matrix_sync(a[0], sa + (kk>>4)*A_CHUNK_H,       16);
    wmma::load_matrix_sync(a[1], sa + (kk>>4)*A_CHUNK_H + 256, 16);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {              // columns wn*64 + pass*32 + {0,16}
        const int col = pass * 32;
        wmma::load_matrix_sync(bf[0], sb + kk*LDB + col,      LDB);
        wmma::load_matrix_sync(bf[1], sb + kk*LDB + col + 16, LDB);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::mma_sync(acc[0][pass*2+j], a[0], bf[j], acc[0][pass*2+j]);
            wmma::mma_sync(acc[1][pass*2+j], a[1], bf[j], acc[1][pass*2+j]);
        }
    }
}
```
Derive **all four** kk-step addresses from the single base pointers `sa`/`sb` (one register each) with `(kk>>4)*A_CHUNK_H` and `kk*LDB` as immediates; do not create an array of pointers or per-step `const __half*` variables.

**Acceptance check before submitting:** the built kernel must report <= 120 registers/thread and the profile must show `Local Memory Spilling Requests = 0` and `L2 Theoretical Sectors Local = 0` (round 7 has 12.6 MB and 29.4 M local sectors on the mma line). If ptxas still spills, drop `a[2]` to `a[1]` with two *row* passes (rows `wm*32+0` and `+16`) — that frees another 8 registers and keeps 8 ldmatrix + 8 mma per pass pair — but do not ship a spilling kernel.

## 2. The A copy writes shared memory 4x wider than needed: change the unit mapping
Measured on round 7: the two A `cp.async` lines produce **67.0 M shared wavefronts against 16.8 M ideal (4x excess, 50 M wasted wavefronts — a third of the kernel's total 151 M excess)**. Cause: with `ar = tid>>3, ac = (tid&7)<<3`, threads 0,1 write 32 B of chunk 0, threads 2,3 jump 4096 B to chunk 1, etc., so a warp writes 16 isolated 32-B pieces instead of four 128-B lines.

Keep the chunk-major A layout and the 2-units-per-thread count, but remap the units so that **each warp writes one contiguous 512-B run of shared memory**:
```cpp
// unit u = tid + i*512  (i = 0,1)  ->  chunk = u>>8 (0..3), row = (u>>1)&127, half = u&1
const int u = tid + i*THREADS;
const int chunk = u >> 8, arow = (u >> 1) & 127, ahalf = u & 1;
// shared destination (chunk-major A, unchanged layout):
__half* dst = a_sh + (chunk*BM + arow)*16 + ahalf*8;
// global source: row (bm+arow) of A, columns k0 + chunk*16 + ahalf*8
const __half* src = Ap_row + chunk*16 + ahalf*8;   // Ap_row = A + (size_t)(bm+arow)*K + k0
```
Lanes 0..31 of a warp then cover rows 0..15 of one chunk = 512 B contiguous (ideal 4 wavefronts), and the global side reads 16 rows x 32 B = 16 sectors = also ideal. Use the same `+ kbase` on the row base as today, and advance by `BK` per k-tile as before. The B copies and their `B_ROWSKIP` immediates stay exactly as they are.

## 3. Everything else unchanged
`cp_wait<0>()` then one `__syncthreads()`, then the other stage's refill, then unconditional `cp_commit()`, then `compute_stage`; 1024 k-tiles per block; `kbase = blockIdx.z*65536`; the epilogue's two 128-column halves of `Csh[128][128]` floats with `atomicAdd` and `e += 512`; `cudaMemsetAsync(C,0,M*N*4,stream)`; `cudaFuncSetAttribute(..., 100352)`.

## 4. Expected effect
`long_scoreboard` 8.47 -> under 2 (16 % of warp time), `mio_throttle` 5.03 -> ~3.5 (shared-store wavefronts), and the tensor pipe from 61 % towards 75 %: kernel time 3.10 -> ~2.4 ms.

## 5. Pitfalls
- Round 6 lost a full round to exactly this spill (128 registers, 12.6 MB local) — verify the register count and the spill metric after building, not just that it compiles.
- Round 4's first two submissions were rejected because the hoisted B pointer dropped `+kbase`; keep it.
- `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
- Never put `cp_wait`/`cp_commit`/`__syncthreads()` in divergent code; the `kt+1 < KTILES` guard is uniform.
- Do not change LDB=264, the A chunk-major index formula, the tile size, or the split-K factor in this round. No tails (1024/128=8, 1024/256=4, KTILES=1024); every C element written by exactly 4 blocks; never skip the memset.
