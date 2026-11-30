
Build on **round 7** (2.961 ms, the fastest by a wide margin: rounds 8-15 all scored 3.02-5.90 ms). Round 7's stall profile is `math_pipe_throttle` 19.2 (healthy), then **`long_scoreboard` 8.47 (spill reloads), `mio_throttle` 5.03, `barrier` 4.55, `wait` 3.82** — i.e. it is starved while the copies and the single block-wide barrier drain. Every attempt to re-plumb the state or the ldmatrix addressing made it slower, so this round keeps **all** of round 7's code structure and only deepens the pipeline from 2 stages to 3, which is possible at BK=32.

## 1. The single change: BK 64 -> 32 with STAGES 3
```
BM = 128, BN = 256, THREADS = 512          // unchanged
BK = 32                                    // was 64
STAGES = 3                                 // was 2
KSPLIT = 65536, KTILES = KSPLIT/BK = 2048  // was 1024
LDA/ldm = 16 for A (chunk-major, unchanged formula)
LDB = BN + 8 = 264                         // unchanged
A_STAGE = BM*BK = 4096 halves,  B_STAGE = BK*LDB = 8448 halves
SMEM_BYTES = STAGES*(A_STAGE+B_STAGE)*2 = 81408    // <= 101376
grid = dim3(4, 8, 4), split-K = 4, warp map wm = warp>>2 / wn = warp&3, warp tile 32x64
```
`cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 81408)`, `__launch_bounds__(512)`.

## 2. Copies per stage: 1 A + 2 B units per thread (was 2 + 4)
```
// A: 512 units of 8 halves -> 1 per thread.  ar = tid>>2, ac = (tid&3)<<3
dst = a_sh + ((ac>>4)*BM + ar)*16 + (ac&15);    src = A + (size_t)(bm+ar)*K + k0 + ac
// B: 1024 units of 8 halves -> 2 per thread.  v = tid + i*512, rb = v>>5, qb = (v&31)<<3
dst = b_sh + rb*LDB + qb;                       src = B + (size_t)(k0+rb)*N + bn + qb
// unit i = 1 is +512 units = +16 rows of B: shared +16*LDB halves, global +16*N  (immediates)
```
Keep round 7's exact unit patterns and its `cp16o<...>` compile-time stage immediates; the halved counts are just the arithmetic consequence of BK=32.

## 3. Loop: 3 stages, 2 groups in flight (round 4's rotation, round 7's helpers)
```
// prologue: load_tile<0>(p, tile 0); cp_commit();  load_tile<1>(p, tile 1); cp_commit();
int cur = 0, nxt = 2;
for (int kt = 0; kt < KTILES; ++kt) {
    cp_wait<1>();          // <= 1 group in flight -> tile kt complete
    __syncthreads();       // also proves the stage we refill below is free
    compute_stage<CUR>(aw, bw, a, bf, acc);       // CUR must be the compile-time stage 0/1/2
    const int nt = kt + STAGES - 1;
    if (nt < KTILES) load_tile<NXT>(p, nt);       // uniform branch; advances Ap/Bp inside
    cp_commit();                                  // always (empty group at the tail)
    cur = (cur+1==STAGES)?0:cur+1;  nxt = (nxt+1==STAGES)?0:nxt+1;
}
```
Make `CUR` and `NXT` compile-time by unrolling the loop by 3 (`kt += 3`, three bodies, guarded by `if (kt+1 < KTILES)` / `if (kt+2 < KTILES)` — those guards were harmless in rounds 3-4 because they only wrap a whole `k_iter`, not a pointer increment). If you prefer, keep the runtime `cur`/`nxt` ints and pass the stage base as a runtime offset added to the shared base — but then verify with the profile that `smsp__inst_executed` does not grow beyond round 7's 259 M.

## 4. Keep byte-for-byte from round 7
`struct Pipe` and its by-reference helpers (do **not** convert to by-value scalars — rounds 10, 11 and 13 lost there), `wmma::load_matrix_sync` calls exactly as written (do **not** hand-write `ldmatrix` PTX — round 15 lost there), the fragment schedule (`a[2]` single buffered, `bf[4]` recycled after its last use, `acc[2][4]`, 6 ldmatrix + 8 mma per kk step, now 2 kk steps per tile), `+kbase` on both pointers, the A chunk-major index and `ldm=16`, the two-half epilogue (`Csh[128][128]` floats, `atomicAdd`, `e += 512`), the launcher memset.

## 5. Gates before submitting
- `Local Memory Spilling Requests` must not exceed round 7's 12.6 MB by much; ideally it drops (only 3 copy addresses live instead of 6). Report the value.
- `smsp__inst_executed` <= 275 M (round 7: 259 M) and `barrier` + `wait` per issued instruction should fall versus round 7's 4.55 + 3.82.
- Correctness: 2048 tiles per block, tile `kt` from stage `kt%3`, 128 blocks, each C element written by exactly 4 blocks, no tails.
- Judge by counters, not ncu durations (round 9 measured 3.01 ms in ncu and scored 4.94 ms).

## 6. Pitfalls
- Do not change BM, BN, THREADS, the warp tile, LDB, the A layout/`ldm`, the epilogue, the state passing or the fragment schedule. Only BK, STAGES, KTILES, SMEM_BYTES and the per-thread copy counts change.
- `cp_wait`, `cp_commit` and `__syncthreads()` must never sit in divergent code; `if (nt < KTILES)` is uniform.
- `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
- Keep `+kbase` on both `Ap` and `Bp` (round 4 was rejected twice for dropping it on B).
- If 3 stages does not build or the epilogue does not fit, fall back to `BK=32, STAGES=2` (smem 54272 B) rather than changing anything else.
