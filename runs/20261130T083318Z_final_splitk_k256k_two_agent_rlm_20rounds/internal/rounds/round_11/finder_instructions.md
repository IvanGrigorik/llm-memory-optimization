
Build on round 10 (3.023 ms). The spill problem is solved — round 10 reports **0 local-memory bytes**, `long_scoreboard` fell 8.47 -> 2.12 and the tensor pipe rose 61.2 -> 68.9 % — but the kernel is now **instruction bound**: `smsp__inst_executed` grew 259 M (round 7) -> 372 M (round 10), and the extra instructions cost exactly the time the spills used to cost. This round removes that overhead and changes **nothing else**: same tile 128x256, BK=64, STAGES=2, chunk-major A (ldm=16), LDB=264, 512 threads, warp tile 32x64, the same fragment schedule (`a[2]` single buffered, `bf[4]` recycled, `acc[2][4]`), split-K=4, epilogue, memset, `cudaFuncSetAttribute(100352)`. Same literal name `gemm_kernel`, same `launch_gemm` signature.

## 1. Where the 113 M extra instructions are (round-10 per-line counts, 372.3 M total)
Per-line counts:
|---|---|---|
- `Bp += BKN;` (the call-site advance) 48.41 M = 13.0 % of all instructions;
- `__hmma_m16n16k16_ld_b` 58.77 M (round 7 had 35.74 M) = 15.8 %;
- `const int tid = threadIdx.x` (setup rematerialised inside the loop) 17.84 M = 4.8 %;
- `const int wm = ... wn = ...` 5.25 M; `__hmma_m16n16k16_ld_a` 26.23 M (round 7 had 19.96 M).
Per warp per k-tile the kernel issues 177 instructions where 64 HMMA + 40 LDSM + 12 cp.async + ~10 = ~126 are needed. The `Bp += BKN` line is a single 64-bit pointer bump that ptxas expanded to ~23 instructions per k-tile because it sits inside the `if (d1) { ... }` guard and gets re-derived from `B + (size_t)(kbase+rb)*N + bn + qb + kt*BKN` each iteration. The `tid`/`wm`/`wn` lines are the same rematerialisation of the block/thread setup.

## 2. Change: peel the tail so the hot loop has no guards and no address re-derivation
Add a template `bool DO_LOAD` to the iteration body and make the copy block disappear at compile time:
```cpp
template <int CUR, bool DO_LOAD, typename AFrag, typename BFrag, typename AccT>
__device__ __forceinline__ void k_iter(const __half* Ap, const __half* Bp, unsigned asa, unsigned bsa,
                                       const __half* aw, const __half* bw, AFrag (&a)[2], BFrag (&bf)[4],
                                       AccT (&acc)[2][4]) {
    cp_wait<0>();
    __syncthreads();
    if (DO_LOAD) {
        constexpr unsigned BASE = static_cast<unsigned>(CUR) * STAGE_B;
        constexpr unsigned BB   = BASE + static_cast<unsigned>(A_BYTES);
        cp16o<BASE>(asa, Ap);  cp16o<BASE + AU>(asa, Ap + A_ROWSKIP);
        cp16o<BB>(bsa, Bp);    cp16o<BB + BU>(bsa, Bp + B_ROWSKIP);
        cp16o<BB + 2*BU>(bsa, Bp + 2*B_ROWSKIP);
        cp16o<BB + 3*BU>(bsa, Bp + 3*B_ROWSKIP);
        cp_commit();
    }
    compute_stage<CUR>(aw, bw, a, bf, acc);
}
```
and in the kernel (KTILES = 1024 is a compile-time constant):
```cpp
for (int kt = 0; kt < KTILES - 2; kt += 2) {         // no guards, no `d0`/`d1` booleans
    k_iter<0, true >(Ap, Bp,           asa, bsa, aw, bw, a, bf, acc);
    k_iter<1, true >(Ap + BK, Bp + BKN, asa, bsa, aw, bw, a, bf, acc);
    Ap += 2 * BK;                                     // unconditional, one 64-bit add each
    Bp += 2 * BKN;
}
k_iter<0, false>(Ap, Bp, asa, bsa, aw, bw, a, bf, acc);          // last two tiles: compute only
k_iter<1, false>(Ap, Bp, asa, bsa, aw, bw, a, bf, acc);
```
The two peeled iterations consume the stages that the prologue and the last main-loop iteration filled, so the result is identical; no copy is issued for a tile that does not exist, so nothing reads past the block's k-range and the shared buffers are never overwritten with stale data. `cp_wait<0>` + `__syncthreads()` stay in every iteration (they are outside any divergent branch), and `cp_commit()` now sits inside `if (DO_LOAD)` which is compile-time.

## 3. Change: compute the per-thread setup exactly once, outside all loops
Before the prologue, once, into `const` scalars: `ar`, `ac`, `rb`, `qb` (as today), the two shared byte addresses `asa`, `bsa` (`sbase + constant`), and the two global pointers `Ap`, `Bp`. They must not be recomputed inside `k_iter` or the loop; `k_iter` receives them by value and only uses them. If ptxas still re-derives them, add `__builtin_assume`-style hints by making them `const` locals in `gemm_kernel` and marking `k_iter`'s parameters `const __half* __restrict__ Ap`.

## 4. Change: make the B ldmatrix address a single `base + immediate`
`compute_stage` keeps its exact schedule, but write the recycle load with an explicit compile-time offset so only one add is needed:
```cpp
wmma::load_matrix_sync(bf[j], sb + (kk + 16) * LDB + j * 16, LDB);   // kk, j unrolled -> immediate
```
with `sb` a `const __half*` computed once per call (`sb = bw + CUR*STAGE_H + A_TILE`). Do not introduce per-step pointer variables.

## 5. Acceptance checks
- `smsp__inst_executed` must drop well below 300 M (from 372 M) and `Local Memory Spilling Requests` must stay **0**.
- Registers must stay <= 128 with no `LDL`/`STL`.
- Correctness: grid `dim3(4,8,4)` = 128 blocks, each C element written by exactly 4 blocks, memset kept, no tail handling in M/N/K beyond the peeled 2 k-tiles (KTILES=1024 even).

## 6. Only if the above is done and there is room left
If registers after the diet are <= 112 and spills are still 0, spend them on `bf_next[4]` (+16 regs) so the B fragments for `kk+16` are loaded before the current step's mma instead of after its last use — this attacks `short_scoreboard` 2.05. Do not do this if it costs registers that bring back spills or push past 128.

## 7. Expected effect
Cutting ~30 % of the issued instructions (mostly the 48 M pointer bump and the 24 M of rematerialised setup) with `issue_active` at 12.6 % and `warps_eligible` 0.25 should take the tensor pipe from 68.9 % to ~80 %: kernel time 3.13 -> ~2.6 ms, measured ~2.5 ms.

## 8. Pitfalls
- Do not touch the fragment schedule, the copy unit mappings, the tile, BK, STAGES, LDB or split-K (rounds 8 and 9 lost 2x by combining changes).
- Keep `+kbase` on both `Ap` and `Bp` (round 4's first submissions dropped it on B and were rejected).
- `using namespace nvcuda;` inside every device helper that names `wmma`.
- `cp_wait`/`cp_commit`/`__syncthreads()` must never be in divergent code; `DO_LOAD` is a template parameter, so `if (DO_LOAD)` is not a branch.
- No `if (kt + 1 < KTILES)` / `if (kt + 2 < KTILES)` booleans: that produced the 48 M-instruction pointer bump.
