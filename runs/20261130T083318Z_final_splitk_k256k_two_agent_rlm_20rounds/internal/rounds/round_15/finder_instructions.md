
Build on **round 13** (correct, 4.705 ms, **0 spill bytes**, `long_scoreboard` 2.68 vs round 7's 8.47) and fix the one thing that made it slower than round 7. Round 13's structure — by-value copy state, no struct, unconditional select-clamped copies, unconditional pointer advance — is the right one; its regression is entirely in the fragment-load addressing. Everything else about round 7's geometry stays: tile 128x256, BK=64, STAGES=2 load-before-compute, chunk-major A (ldm=16), padded B (LDB=264), 512 threads, `wm=warp>>2/wn=warp&3`, warp tile 32x64, `a[2]` single buffered + `bf[4]` recycled after its last use + `acc[2][4]`, 6 ldmatrix + 8 mma per kk step, split-K=4 grid (4,8,4), shared-memory split-K epilogue + `atomicAdd`, launcher memset, `cudaFuncSetAttribute(100352)`, `__launch_bounds__(512)`.

## 1. The exact defect to fix (measured per-line warp-instruction counts)
| line | round 7 | round 13 |
|---|---|---|
| `__hmma_m16n16k16_ld_b` | 35.74 M | **76.55 M** |
| `__hmma_m16n16k16_ld_a` | 19.96 M | **34.60 M** |
| total `smsp__inst_executed` | 259 M | 323 M |
The `ldmatrix` lines carry 1.7-2.1x the instructions they should, i.e. each `wmma::load_matrix_sync` got an extra address instruction. Cause: round 13 derived the generic shared pointers used by `compute_stage` from the **unsigned** shared addresses (`asa`/`bsa`), so every `ldmatrix` needed a shared→generic conversion. Keep two separate, independent bases and never convert one into the other.

## 2. Two independent base sets, each computed exactly once in `gemm_kernel`
```cpp
extern __shared__ __align__(128) __half smem[];
const unsigned asa = static_cast<unsigned>(__cvta_generic_to_shared(smem));       // for cp16o only
const unsigned bsa = asa + A_BYTES;                                              // for cp16o only
const __half* aw = smem;                                                         // generic, for ldmatrix
const __half* bw = smem + A_TILE;                                                // generic, for ldmatrix
```
`compute_stage<CUR>(aw, bw, ...)` must keep round 7's body verbatim: `const __half* sa = aw + CUR*STAGE_H; const __half* sb = bw + CUR*STAGE_H + A_TILE;` and then only `base + compile-time immediate` expressions (`sa + (kk>>4)*A_CHUNK_H + 256`, `sb + (kk+16)*LDB + j*16`). No `__cvta_*`, no `reinterpret_cast` from an integer inside `compute_stage`, no per-step pointer variables.

## 3. Keep round 13's copy/loop structure (it is correct and spill-free)
```cpp
template <int ST>
__device__ __forceinline__ void load_tile(unsigned asa, unsigned bsa, const __half* Ap, const __half* Bp) {
    constexpr unsigned BASE = ST*STAGE_B, AU = A_UNIT_H*2, BU = B_UNIT_H*2, BB = BASE + A_BYTES;
    cp16o<BASE>(asa, Ap);                     cp16o<BASE + AU>(asa, Ap + A_ROWSKIP);
    cp16o<BB>(bsa, Bp);                       cp16o<BB + BU>(bsa, Bp + B_ROWSKIP);
    cp16o<BB + 2*BU>(bsa, Bp + 2*B_ROWSKIP);  cp16o<BB + 3*BU>(bsa, Bp + 3*B_ROWSKIP);
}
for (int kt = 0; kt < KTILES; kt += 2) {                    // KTILES = 1024
    cp_wait<0>(); __syncthreads();
    load_tile<1>(asa, bsa, (kt+1 < KTILES) ? Ap : Ap - BK, (kt+1 < KTILES) ? Bp : Bp - BKN);
    cp_commit();
    compute_stage<0>(aw, bw, a, bf, acc);
    Ap += BK; Bp += BKN;
    cp_wait<0>(); __syncthreads();
    load_tile<0>(asa, bsa, (kt+2 < KTILES) ? Ap : Ap - BK, (kt+2 < KTILES) ? Bp : Bp - BKN);
    cp_commit();
    compute_stage<1>(aw, bw, a, bf, acc);
    Ap += BK; Bp += BKN;
}
```
`Ap`, `Bp` are plain scalars in the kernel (round 13's shape: `Ap = A + (size_t)(bm+ar)*K + kbase + ac`, `Bp = B + (size_t)(kbase+rb)*N + bn + qb`), advanced by the straight-line `+=` shown. No `struct`, no reference parameters, no `if` around a pointer increment. The last-trip clamp re-reads the block's own tile `KTILES-1` into the stage just consumed — in bounds, and tile `kt` still always comes from stage `kt&1`.

## 4. Gates before submitting
- `Local Memory Spilling Requests = 0` and registers <= 128 (round 13 already achieved this; do not regress it).
- **`smsp__inst_executed` <= 275 M** and specifically `ld_b` ≈ 36 M, `ld_a` ≈ 20 M in the profile. If the ldmatrix lines are still ~2x, the generic pointers are being re-derived — inspect the SASS and make sure each `ldmatrix` is one `LDSM.16.M88.4` with an immediate offset.
- Correctness: 1024 tiles computed in order from stage `kt&1`; every C element written by exactly 4 blocks; memset kept; no tails.

## 5. Expected effect
Round 13 has 0 spills and `long_scoreboard` 2.68 (round 7: 8.47) but pays 64 M extra instructions. Removing those 64 M while keeping the spill fix should land near 2.6-2.7 ms: tensor pipe from 61 % (round 7) towards 72 %, `long_scoreboard` under 3, instructions back to round 7's 259 M.

## 6. Pitfalls
- Do not remap the copy units, do not change LDB, the A chunk-major index, tile, BK, STAGES, warp tile, threads or split-K (rounds 8, 9, 12, 14 each lost 20-85 % by changing one of those).
- Keep `+kbase` on both `Ap` and `Bp` (round 4 was rejected twice for dropping it on B).
- `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
- Never put `cp_wait`/`cp_commit`/`__syncthreads()` in divergent code; the clamps are uniform selects.
- Judge by counters, not ncu durations (round 9 measured 3.01 ms in ncu and scored 4.94 ms).
