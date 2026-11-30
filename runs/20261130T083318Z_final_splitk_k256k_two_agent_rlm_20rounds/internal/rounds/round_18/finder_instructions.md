
Build on **round 13** (correct, 4.705 ms, **0 local-memory bytes**, `long_scoreboard` 2.68, `barrier` 1.68). Round 13 has the right structure (no struct, by-value scalars, unconditional select-clamped copies, unconditional pointer advance); it is only 64 M instructions too expensive versus round 7 (323 M vs 259 M) and that is the whole regression. Fix **only those 64 M instructions**, and do it **without hand-written PTX** — round 15 rewrote the fragment loads in PTX and scored 4.986 ms, worse than round 13.

## 1. Exactly where round 13's extra instructions are (its own profile)
| line | round 13 | round 7 target |
|---|---|---|
| `__hmma_m16n16k16_ld_b` | 76.55 M | 35.7 M |
| `__hmma_m16n16k16_ld_a` | 34.60 M | 20.0 M |
| `Bp += BKN;` | 13.81 M | — |
| `__hmma_m16n16k16_mma_f32f32` | 134.2 M | 141.6 M |
So each `wmma::load_matrix_sync` costs ~2 instructions instead of ~1. Round 15's diagnosis was that each one carried an extra `IMAD.U32 R, R0, 0x2, Rbase` — the lane/shared-base arithmetic recomputed per call. Fix that, keep `wmma::load_matrix_sync`.

## 2. Keep two independent base sets, formed once, never converted
```cpp
extern __shared__ __align__(128) __half smem[];
// cp.async side: unsigned byte addresses, only used by cp16o<imm>()
const unsigned asa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
const unsigned bsa = asa + static_cast<unsigned>(A_BYTES);
// ldmatrix side: generic pointers, formed once from smem itself, never from asa/bsa
const __half* aw = smem;
const __half* bw = smem + A_TILE;
```
`compute_stage<CUR>` must be **round 7's body verbatim**, taking `aw`/`bw` as its two pointer arguments:
```cpp
const __half* sa = aw + CUR * STAGE_H;             // A chunk-major, ldm = 16
const __half* sb = bw + CUR * STAGE_H + A_TILE;    // B, LDB = 264
... wmma::load_matrix_sync(a[0], sa + (kk>>4)*A_CHUNK_H,       16);
    wmma::load_matrix_sync(a[1], sa + (kk>>4)*A_CHUNK_H + 256, 16);
    wmma::load_matrix_sync(bf[j], sb + (kk+16)*LDB + j*16,     LDB);
```
No `reinterpret_cast` from an integer, no `__cvta_*` inside `compute_stage`, no per-step pointer variables, no inline asm for `ldmatrix`. If the two bases are formed once as above, each `ldmatrix` compiles to a single `LDSM` with an immediate offset.

## 3. Make the pointer advance a single 64-bit add per tile
Declare the pointers as `unsigned long long` offsets from a base register, or keep them as `const __half*` and advance with `Ap += BK; Bp += BKN;` **in a single rolled loop body** (no `k_iter<0>/k_iter<1>` duplication of the advance, no `if` around it). If the profile still shows more than ~2 M instructions on an advance line, add `#pragma unroll 1` on the k-loop. Round 10 lost 48 M instructions to this exact line, so check it.

## 4. Keep round 13's loop and copies unchanged
```cpp
for (int kt = 0; kt < KTILES; kt += 2) {
    cp_wait<0>(); __syncthreads();
    load_tile<1>(asa, bsa, (kt+1 < KTILES) ? Ap : Ap - BK,  (kt+1 < KTILES) ? Bp : Bp - BKN);
    cp_commit();
    compute_stage<0>(aw, bw, a, bf, acc);
    Ap += BK; Bp += BKN;
    cp_wait<0>(); __syncthreads();
    load_tile<0>(asa, bsa, (kt+2 < KTILES) ? Ap : Ap - BK,  (kt+2 < KTILES) ? Bp : Bp - BKN);
    cp_commit();
    compute_stage<1>(aw, bw, a, bf, acc);
    Ap += BK; Bp += BKN;
}
```
`load_tile<ST>(unsigned asa, unsigned bsa, const __half* Ap, const __half* Bp)` with the six `cp16o<imm>` calls, exactly as round 13. Fragment schedule unchanged (`a[2]` single buffered, `bf[4]` recycled after its last use, `acc[2][4]`, 6 ldmatrix + 8 mma per kk step). Everything else unchanged: tile 128x256, BK=64, STAGES=2, chunk-major A `ldm=16`, LDB=264, 512 threads, `wm=warp>>2/wn=warp&3`, split-K=4 grid (4,8,4), epilogue in the dead buffer + `atomicAdd`, launcher memset, `cudaFuncSetAttribute(100352)`, `__launch_bounds__(512)`.

## 5. Gates (report every number)
- `Local Memory Spilling Requests = 0` and registers <= 128 (round 13 already had this — do not regress it).
- **`smsp__inst_executed <= 270 M`**, with `ld_a` ≈ 20 M and `ld_b` ≈ 36 M in the per-line profile. This is the acceptance criterion that matters.
- `sm__pipe_tensor_cycles_active` >= 61 % and `long_scoreboard` <= 3 per issued instruction.
- Correctness: 1024 tiles in order from stage `kt&1`, 128 blocks, every C element written by exactly 4 blocks, memset kept, no tails.

## 6. Pitfalls
- Do not write `ldmatrix`/`mma` PTX by hand (round 15 lost 6 %), do not convert the state back to a `struct` with reference parameters (rounds 7/17 spill 12.6 MB there), do not remap the copy units (round 12), do not change tile, BK, STAGES, LDB, threads, warp tile or split-K (rounds 8, 9, 14, 16 all lost).
- `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
- Never put `cp_wait`/`cp_commit`/`__syncthreads()` in divergent code; the clamps are uniform selects.
- Keep `+kbase` on both `Ap` and `Bp` (round 4 was rejected twice for dropping it on B).
- Judge by counters, not ncu durations (round 9 measured 3.01 ms in ncu and scored 4.94 ms).
