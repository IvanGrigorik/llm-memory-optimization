
Build on **round 19** (2.991 ms, 0 local-memory bytes, tensor pipe 68.9 %, best stall profile). Change **only the fragment addressing inside `compute_stage`**: hoist one A pointer and one B pointer per kk step so that all six `ldmatrix` become `register + immediate`. Keep the schedule, the register count and everything else exactly as round 19.

## 1. The measured problem (round 19 per-line counts, 363.8 M issued instructions)
| line | instructions | ideal |
|---|---|---|
| `__hmma_m16n16k16_ld_b` | **76.55 M** | ~33.6 M |
| `__hmma_m16n16k16_ld_a` | **34.60 M** | ~16.8 M |
| `__hmma_m16n16k16_mma_f32f32` | 134.2 M | (fine) |
So the 6 `ldmatrix` per kk step cost ~2.2 instructions each instead of 1: 111 M of 364 M instructions (30 %) are spent on fragment address arithmetic, and `short_scoreboard` is 3.33 per issued instruction because those extra integer ops sit between an `ldmatrix` and the `mma` that consumes it. Round 7 (the 2.961 ms kernel) needed only 55.7 M for the same 6 loads, so one instruction per load is achievable — its addresses were formed as a single pointer plus immediates.

## 2. The change: two running pointers, everything else immediate
Inside `compute_stage<CUR>`, replace every computed fragment address with an immediate offset off two pointers that are advanced once per kk step:
```cpp
const __half* sak = sa;          // A chunk-major base for the current kk (ldm = 16)
const __half* sbk = sb;          // B base for the current kk (LDB = 264)
// a[0] = rows wm*32+0..15, a[1] = rows wm*32+16..31  ->  sak + 0 / sak + 256
// bf[j] = columns wn*64 + j*16                       ->  sbk + j*16
```
So the loop body contains only these forms, with **no** `(kk>>4)*A_CHUNK_H` and **no** `kk*LDB` expressions inside it:
```cpp
#pragma unroll
for (int kk = 0; kk < BK; kk += 16) {
    // pass 0: columns +0, +16 ; pass 1: columns +32, +48
    wmma::load_matrix_sync(bf[0], sbk,      LDB);
    wmma::load_matrix_sync(bf[1], sbk + 16, LDB);
    ... 4 mma with a[0]/a[1] ...
    wmma::load_matrix_sync(bf[0], sbk + 32, LDB);     // pass 1
    wmma::load_matrix_sync(bf[1], sbk + 48, LDB);
    ... 4 mma ...
    // A refill for the next kk step (keep round 19's placement, right after each slot's last mma):
    wmma::load_matrix_sync(a[0], sak + A_CHUNK_H,       16);
    wmma::load_matrix_sync(a[1], sak + A_CHUNK_H + 256, 16);
    sak += A_CHUNK_H;      // one add per kk step
    sbk += LDB;            // one add per kk step
}
```
(Keep round 19's exact mma/refill interleaving and its `acc[i][j]` mapping; the only difference is that the six addresses are now `sak`/`sbk` + literal constants instead of expressions in `kk`. If your current code already writes them as `sb + (kk+16)*LDB + j*16`, that multiplication is exactly what has to go.)

## 3. Everything else stays byte-for-byte from round 19
Tile 128x256, BK=64, STAGES=2 load-before-compute, chunk-major A (`ldm=16`), padded B (`LDB=264`), 512 threads, `wm=warp>>2/wn=warp&3`, warp tile 32x64, split-K=4 grid (4,8,4), the by-value copy state (`asa`/`bsa` for `cp16o`, `aw`/`bw` for the `wmma` loads), the six `cp16o<imm>` copies, the rolled loop with select-clamped tile pointers and unconditional `Ap += BK; Bp += BKN;`, the A double buffer + `bf[2]` two-pass recycling (88 fragment registers), the shared-memory split-K epilogue with `atomicAdd`, the launcher memset, `cudaFuncSetAttribute(100352)`, `__launch_bounds__(512)`.

## 4. Gates before submitting (report each number)
- **`smsp__inst_executed` <= 315 M** (round 19: 322.8 M... use <= 310 M if you can), with `ld_a` ≈ 17 M and `ld_b` ≈ 34 M per line.
- `Registers Per Thread` <= 128 and **`Local Memory Spilling Requests = 0`** (round 19 has both; this change adds two live pointers, so if ptxas spills, drop the two running pointers and revert to round 19's expressions unchanged rather than shipping a spilling kernel).
- `short_scoreboard` <= 2.8 per issued instruction (round 19: 3.33) and `sm__pipe_tensor_cycles_active` >= 69 %.
- Correctness: 1024 k-tiles per block, tile `kt` from stage `kt&1`, 128 blocks, every C element written by exactly 4 blocks, memset kept, no tails; `acc[i][j]` still maps to output columns `wn*64 + j*16`.

## 5. Pitfalls
- Do not change the copies, unit mappings, LDB, the A layout, BK, STAGES, threads, warp tile or split-K: rounds 8, 9, 12, 14, 16 each lost 20-85 % there.
- Do not hand-write `ldmatrix`/`mma` PTX (round 15 lost 6 %) and do not reintroduce a `struct` with reference parameters (rounds 7/17 spill 12.6 MB).
- `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
- `cp_wait`, `cp_commit`, `__syncthreads()` never in divergent code.
- Judge by counters, not ncu durations: round 13 measured 3.09 ms in ncu and scored 4.705 ms, round 18 measured 3.10 ms and scored 3.009 ms.
