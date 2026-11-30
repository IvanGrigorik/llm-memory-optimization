
Build on **round 7** (2.961 ms, the fastest; rounds 8-16 all scored 3.02-5.90 ms). Change **exactly one thing**: free 8 registers by single-buffering the A fragment, so ptxas stops spilling round 7's copy state. Do not restructure anything else.

## 1. Why this and only this (measured)
- Round 7: 259 M instructions, **128 registers, 12.6 MB local-memory traffic**, `long_scoreboard` 8.47 per issued instruction (~18 % of all warp-cycles) — the spilled `struct Pipe` reloads. Tensor pipe 61.2 % of peak.
- Round 16 (3 stages, BK=32): 0 spills and tensor pipe 69.7 %, but **417 M instructions** -> 3.838 ms. Round 10 (0 spills, by-value state): 372 M instructions -> 3.023 ms. Rounds 13/15 (0 spills, other re-plumbing): 323-343 M -> 4.7-5.0 ms.
- Conclusion: the score tracks **instruction count** far more than the tensor-pipe %, so the fix must remove the spill **without adding a single instruction**. Round 7's fragment set is `a[2]` 16 + `bf[4]` 16 + `acc[2][4]` 64 = 96 registers; the remaining 32 hold the `Pipe` state, the pointers and the loop. Dropping the A double buffer gives 88 fragment registers and 8 registers of slack for the state — the smallest possible change that can end the spill.

## 2. The new `compute_stage` (nothing else in the file changes)
Keep `struct Pipe`, the by-reference helpers, the loop, `cp16o`, the stage immediates, the epilogue and the launcher exactly as round 7. Only the fragment array and the inner loop change:
```cpp
wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a;   // ONE buffer, 8 registers
wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bf[4];
wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][4];          // unchanged, 64 registers

// preload B for kk = 0 (unchanged)
for (int j = 0; j < 4; ++j) wmma::load_matrix_sync(bf[j], sb + (wn*64 + j*16), LDB);

#pragma unroll
for (int kk = 0; kk < BK; kk += 16) {                     // 4 steps, kk is an immediate
    // i = 0: rows wm*32 + 0..15
    wmma::load_matrix_sync(a, sa + (kk>>4)*A_CHUNK_H, 16);
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::mma_sync(acc[0][j], a, bf[j], acc[0][j]);
    // i = 1: rows wm*32 + 16..31  (same registers reused)
    wmma::load_matrix_sync(a, sa + (kk>>4)*A_CHUNK_H + 256, 16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::mma_sync(acc[1][j], a, bf[j], acc[1][j]);
        if (kk + 16 < BK)                                  // compile-time under the unroll
            wmma::load_matrix_sync(bf[j], sb + (kk+16)*LDB + j*16, LDB);   // bf[j] dead here
    }
}
```
LDSM count is unchanged (2 A + 4 B = 6 per kk step), MMA count unchanged (8 per kk step), and `bf[j]` is still recycled right after its last use. All addresses stay `base + compile-time immediate` off the two generic bases `sa`/`sb` (do not touch how they are formed).

## 3. Gates before submitting (report the numbers in your summary)
- `Registers Per Thread` <= 128 **and `Local Memory Spilling Requests = 0`**.
- **`smsp__inst_executed` <= 275 M** (round 7: 259 M). If it grows, you changed something other than the fragment buffer — revert that part.
- `sm__pipe_tensor_cycles_active` >= 61 % of peak and `long_scoreboard` per issued instruction <= 3 (round 7: 8.47).
- Correctness: 1024 k-tiles per block, tile `kt` from stage `kt&1`, grid (4,8,4), every C element written by exactly 4 blocks, memset kept, no tails.

## 4. If it still spills (fallback, in this order, and say which you used)
(a) Mark the `Pipe` members `const` where possible and hoist `a_sh`/`b_sh` to file-scope-free `const unsigned` locals in `gemm_kernel` (they are already immediates in `cp16o`);
(b) additionally give the accumulator a `#pragma unroll 1` on the kk loop to shorten live ranges.
Do **not** convert `Pipe` to by-value scalars, do not hand-write `ldmatrix` PTX, do not change the tile, BK, STAGES, LDB, thread count, warp tile, copy unit mappings or split-K: rounds 8-16 lost 2-85 % on exactly those.

## 5. Pitfalls
- `using namespace nvcuda;` must be inside every device helper that names `wmma` (round 1 failed to compile on this).
- `cp_wait`, `cp_commit`, `__syncthreads()` must never sit in divergent code; `if (nt < KTILES)` is uniform.
- Keep `+kbase` on both `Ap` and `Bp` (round 4 was rejected twice for dropping it on B).
- Judge by counters, not ncu durations: round 9 measured 3.01 ms in ncu but scored 4.94 ms, round 16 measured 3.15 ms and scored 3.84 ms.
