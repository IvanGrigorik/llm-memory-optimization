
Build on **round 7** (2.961 ms, the fastest). Keep its structure byte-for-byte: tile 128x256, BK=64, STAGES=2 with load-before-compute, chunk-major A (ldm=16), padded B (LDB=264), 512 threads, warp map `wm=warp>>2 / wn=warp&3`, warp tile 32x64, the exact fragment schedule (`a[2]` single buffered, `bf[4]` recycled after its last use, `acc[2][4]`, 6 ldmatrix + 8 mma per kk step), split-K=4 grid (4,8,4), the shared-memory split-K epilogue with `atomicAdd`, the launcher memset, `cudaFuncSetAttribute(..., 100352)`. Same literal name `gemm_kernel`, same `launch_gemm` signature. Change **only the A copy's unit mapping**.

## 1. The measured problem
In round 7 the two A `cp.async` lines produce **67.0 M shared-memory wavefronts against 16.8 M ideal** — 50 M wasted wavefronts, a third of the kernel's total 151 M excess. Cause: with `ar = tid>>3, ac = (tid&7)<<3`, lanes 0,1 of a warp write 32 B of A chunk 0, lanes 2,3 jump 4096 B to chunk 1, and so on, so one warp's store touches 16 isolated 32-B pieces instead of four 128-B lines. That inflates `stall:mio_throttle` (5.03 per issued instruction, 16 % of warp time) on the shared LSU pipe. (Round 8 changed this together with the fragment schedule and lost 2x; the remap itself has never been measured alone.)

## 2. The change: one contiguous 512-B shared run per warp
Keep the chunk-major A layout and the 2-units-per-thread count. Only remap which (chunk, row, half) each unit covers:
```cpp
// A tile: 4 k-chunks of 16 columns x 128 rows x 16 halves. 1024 units of 8 halves, 2 per thread.
// unit index u = tid + i*512   (i = 0,1)
const int u     = tid + i * THREADS;         // THREADS = 512
const int chunk = u >> 8;                    // 0..3   (256 units per chunk)
const int arow  = (u >> 1) & 127;            // 0..127 (2 units per row)
const int ahalf = u & 1;                     // 0 or 1
// shared destination (layout unchanged, index formula unchanged):
cp16o<AOFF>(asa, ...);  // dst = a_sh + (chunk*BM + arow)*16 + ahalf*8
// global source: row (bm+arow) of A, columns k0 + chunk*16 + ahalf*8
```
Lanes 0..31 of a warp then cover rows 0..15 of a single chunk: 512 contiguous bytes of shared memory (4 ideal wavefronts) and 16 rows x 32 B of global memory (16 ideal sectors). Unit `i = 1` is `u + 512`, i.e. the **same row and half, chunk + 2**, so its shared offset is `+2*BM*16` halves and its global offset `+32` halves — both compile-time immediates on top of the `i = 0` address, so the copy still uses exactly one shared register and one global pointer for A.

Keep the `+kbase` on the A row base (`A + (size_t)(bm+arow)*K + kbase + ac`) and advance the row pointer by `BK` per k-tile, exactly as round 7 does. **Do not touch the B copies** (their unit mapping, `B_ROWSKIP` immediates and `+kbase` stay as they are), and do not touch the prologue/epilogue.

## 3. Acceptance checks before submitting
- The A `cp.async` lines must report `L1 Wavefronts Shared` close to `L1 Wavefronts Shared Ideal` (round 7: 50.3 M vs 12.6 M on line `cp16o<BASE>(...)`, and 16.7 M vs 4.2 M on the second A line).
- `Local Memory Spilling Requests` must stay **0** and registers <= 128 (round 7: 128, 0 bytes; round 10 got the same with the by-value scalar state — keep that property: no struct, no by-reference parameters).
- Correctness: every (row, column) of the A k-tile must be written exactly once per tile. Check the mapping by hand for `u = 0` (chunk 0, row 0, half 0 -> shared index 0, global `A[bm+0][k0+0]`), `u = 1` (chunk 0, row 0, half 1 -> shared 8, global `A[bm][k0+8]`), `u = 2` (chunk 0, row 1, half 0 -> shared 16, global `A[bm+1][k0]`), `u = 256` (chunk 1, row 0, half 0 -> shared 2048, global `A[bm][k0+16]`), `u = 1023` (chunk 3, row 127, half 1 -> shared 8184, global `A[bm+127][k0+56]`).
- A warp's 32 lanes must write `a_sh + (chunk*BM + arow)*16 + ahalf*8` with `arow` running 0..15 and `ahalf` 0,1 — 16 rows x 32 B contiguous only if the shared index is `(chunk*BM + arow)*16 + ahalf*8`; if your compiler folds the two units differently, keep this exact expression.

## 4. Do not judge by ncu durations
Round 9 profiled at 3.01 ms in ncu but was scored 4.94 ms by the harness; round 7 profiled at 3.10 ms and scored 2.96 ms. Use ncu only for counters (wavefronts, sectors, spills, stalls), never for time.

## 5. Expected effect
Removing ~50 M of 151 M excess shared wavefronts takes `mio_throttle` from 5.03 towards ~2.5 and `barrier` (3.27) with it, so the tensor pipe (61 % of peak in round 7) should gain a few points: target 2.85 ms.

## 6. Pitfalls
- Do not combine this with any other change: no fragment-schedule edits, no `bf[2]` passes, no warp-count or warp-tile change, no stage-count change, no epilogue change.
- `using namespace nvcuda;` must be inside every device helper that names `wmma` (round 1 failed to compile on this).
- `cp_wait`, `cp_commit` and `__syncthreads()` must stay outside divergent code; the `kt + 1 < KTILES` guard is uniform.
- Dropping `+kbase` on the B pointer was rejected twice in round 4 — keep it.
- No tails (1024/128=8, 1024/256=4, KTILES=1024); every C element written by exactly 4 blocks; never skip the memset.
