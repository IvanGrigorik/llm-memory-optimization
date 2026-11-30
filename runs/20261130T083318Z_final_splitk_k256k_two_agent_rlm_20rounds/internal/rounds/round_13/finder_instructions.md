
Build on **round 7** (2.961 ms, fastest). Keep everything about it except the per-thread copy state, which is what spills: tile 128x256, BK=64, STAGES=2, load-before-compute, chunk-major A (ldm=16), padded B (LDB=264), 512 threads, `wm=warp>>2/wn=warp&3`, warp tile 32x64, fragments `a[2]` single buffered + `bf[4]` recycled after last use + `acc[2][4]`, 6 ldmatrix + 8 mma per kk step, the A/B copy **unit mappings unchanged**, split-K=4 grid (4,8,4), shared-memory split-K epilogue + `atomicAdd`, launcher memset, `cudaFuncSetAttribute(...,100352)`, `__launch_bounds__(512)`.

## 1. Evidence
- Round 7: 128 regs, **12.6 MB local traffic**, `long_scoreboard` 8.47 per issued instruction (17.8 % of warp samples), all on copy/ldmatrix lines that reload a spilled address (`STL [R1+0x14]` / `LDL R2,[R1+0x14]`). Cause: `struct Pipe` (2 pointers + 2 `unsigned`) is passed as `Pipe&`, so nvcc puts it in local memory.
- Round 10 removed the struct and did reach **0 spill bytes** / `long_scoreboard` 2.12, but cost 113 M extra instructions (372 M vs 259 M) because the pointer advance sat behind `if (d0)`/`if (d1)` guards (`Bp += BKN;` alone: 48.4 M). Round 11 then peeled the tail and got the tile order wrong.
- Round 12 remapped the A copy units and was slower (3.57 ms, L2 read sectors 268 M -> 303 M, new `lg_throttle` 4.46), so keep round 7's unit mappings.

**The fix: by-value state at zero extra instruction cost** — make the copies unconditional and clamp the tile with a select instead of guarding it.

## 2. Exact loop (no guards, no peeling, no struct, no reference parameters)
```cpp
template <int ST>
__device__ __forceinline__ void load_tile(unsigned asa, unsigned bsa,
                                          const __half* Ap, const __half* Bp) {
    constexpr unsigned BASE = ST * STAGE_B, AU = A_UNIT_H * 2, BU = B_UNIT_H * 2;
    constexpr unsigned BB = BASE + A_BYTES;
    cp16o<BASE>(asa, Ap);                    cp16o<BASE + AU>(asa, Ap + A_ROWSKIP);
    cp16o<BB>(bsa, Bp);                      cp16o<BB + BU>(bsa, Bp + B_ROWSKIP);
    cp16o<BB + 2*BU>(bsa, Bp + 2*B_ROWSKIP); cp16o<BB + 3*BU>(bsa, Bp + 3*B_ROWSKIP);
}
// Ap, Bp, asa, bsa: plain const-init scalars, declared once before the prologue
for (int kt = 0; kt < KTILES; kt += 2) {                      // KTILES = 1024
    cp_wait<0>(); __syncthreads();
    load_tile<1>(asa, bsa, (kt+1 < KTILES) ? Ap : Ap - BK,    // stage 1 <- tile kt+1
                           (kt+1 < KTILES) ? Bp : Bp - BKN);  // (clamped on the last trip)
    cp_commit();
    compute_stage<0>(aw, bw, a, bf, acc);                     // tile kt   <- stage 0
    Ap += BK; Bp += BKN;                                      // unconditional, straight-line
    cp_wait<0>(); __syncthreads();
    load_tile<0>(asa, bsa, (kt+2 < KTILES) ? Ap : Ap - BK,    // stage 0 <- tile kt+2
                           (kt+2 < KTILES) ? Bp : Bp - BKN);
    cp_commit();
    compute_stage<1>(aw, bw, a, bf, acc);                     // tile kt+1 <- stage 1
    Ap += BK; Bp += BKN;
}
```
- The redundant last copy re-reads the existing tile `KTILES-1` (in bounds, same block k-range) into the stage just consumed: no copy skipped, no out-of-range read, tile `kt` always from stage `kt&1`.
- Per iteration the only cost is one 64-bit select pair per copy — no branch, no `do_load` predicate, no pointer re-derivation.
- `cp_wait`/`__syncthreads`/`cp_commit` stay outside divergent code; the selects are uniform.
- Prologue as round 7: `load_tile<0>(asa, bsa, Ap, Bp); cp_commit(); Ap += BK; Bp += BKN;` for tile 0 (2 stages, 1 group in flight).

## 3. Register rules
Live per thread: `Ap`, `Bp` (4), `asa`, `bsa` (2), loop counter, `aw`/`bw`, and 88 fragment regs (`a` 8 + `bf` 16 + `acc` 64). No struct, no arrays of pointers, no per-step temporaries. Fragment arrays may stay references (register arrays); no other parameter may be a reference to mutable state.

## 4. Gates before submitting
- `Local Memory Spilling Requests = 0`, no `LDL`/`STL` in the inner loop, registers <= 128.
- `smsp__inst_executed` <= 300 M (round 7: 259 M). If higher, inspect the loop SASS and make the advance a plain 64-bit add.
- Correctness: all 1024 tiles computed in order from stage `kt&1`; each C element written by exactly 4 blocks; memset kept.
- Judge by counters, not ncu durations: round 9 measured 3.01 ms in ncu and scored 4.94 ms.

## 5. Expected effect
Removing 12.6 MB of spills and their 17.8 % share of warp samples at round-7 instruction cost should lift the tensor pipe from 61 % towards 75 %: target <= 2.7 ms.

## 6. Pitfalls
- Do not remap copy units or change LDB, the A chunk-major index, tile, BK, STAGES, warp tile, threads or split-K.
- Keep `+kbase` on both `Ap` and `Bp` (round 4 was rejected twice for dropping it on B).
- The `Ap - BK` / `Bp - BKN` clamps rely on the last trip re-reading tile `KTILES-1`; keep them pointer differences.
- `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
- Never put a pointer increment behind an `if`: rounds 10 and 11 lost exactly there.
