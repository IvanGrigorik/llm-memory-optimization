
GOAL: cut the dequant ALU per mma in half while keeping 20 warps, now that the DRAM stream is off the critical path. Round 22 (fastest, 33.38 us / 151.6x) proved the L2-persistence window removed the 22.5 MB DRAM stream: the harness time dropped 29 % while the kernel is unchanged. What is left is instruction issue and L2 traffic. Per SM per 128-k chunk round 22 issues 3,554 instructions: dequant 2,007 (SHF 650 + LOP3 717 + HADD2 640 = exactly 3 per weight word, already optimal per word), HMMA 320, LDSM 160, LDS.128 160, FFMA 160, copies ~90, addressing ~250. The dequant is 3 instructions per word and each word feeds only 2 mma because a warp owns ONE m-tile (16 rows). Give each warp TWO m-tiles and the same 3 instructions feed 4 mma. Measured reference: round 13 used exactly this warp shape and issued 11.89M instructions versus round 16's 15.69M (-24 %), and its L2 sector count was identical - it only lost back then because DRAM was the binding constraint (6.36 mio_throttle, DRAM-bound era). That constraint is gone.

## Base = round 22 exactly, including the host-side L2 window
Keep the one-time `cudaStreamSetAttribute(cudaStreamAttributeAccessPolicyWindow)` block that pins `packed_w` (base_ptr = packed_w, num_bytes = min(accessPolicyMaxWindowSize, n*k/8*4), hitRatio 1.0, hitProp Persisting, missProp Streaming, `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` first, all errors swallowed with `cudaGetLastError()`), and the `cudaFuncSetAttribute` guard for the 91,648 B dynamic shared memory. Do not touch the host code otherwise.

## The change: warp = 32 rows x 8 columns (2 m-tiles x 1 n-tile)

`grid(ceil(n/160), 2)` = 138 blocks, `blockDim = 640`, `__launch_bounds__(640, 1)`, **hard register cap 102**.
```
const int w = threadIdx.x >> 5;                  // 0..19
const int rowB = blockIdx.y * 32;                // block's 32 rows (unchanged)
const int colBase = blockIdx.x * 160 + 8 * w;    // this warp's 8 columns (ONE n-tile)
```
Per k16 step: 2 words of the single n-tile -> `b0 = deq_pair(q.x >> sh)`, `b1 = deq_pair(q.y >> sh)`; two `ldm_x4` (m-tile 0 = rows 0..15, m-tile 1 = rows 16..31, addresses `ab + 32*t` and `ab + 16*XS*2 + 32*t`); two `mma16816`:
```
mma16816(gacc[0], a0, b);   // rows 0..15
mma16816(gacc[1], a1, b);   // rows 16..31
```
Per warp per chunk: 8 k-steps x (2 words = 6 dequant instructions + 2 LDSM + 2 mma) + 4 LDS.128 + 8 fold FFMA = ~92 instructions for 16 mma, versus round 22's ~136 for 16 mma. Keep the sub-batch structure (2 k-steps per sub-batch, 8 sub-batches per pair), the A-fragment double buffering (now 2 sets x 2 m-tiles), the weight-word prefetch distance (ring of 2 `uint4` for the single n-tile), `deq_pair`, `mma16816`, the fp32 per-128-k fold (`fmaf(sx, gacc[mt][i], acc[mt][i])` with `sx`/`sy` from the half2 scale pair), and the fold positions (after sub-batch 3 into chunk A's scale, after sub-batch 7 into chunk B's).

Registers: `acc[2][4]` + `gacc[2][4]` = 16 floats, A sets 16, weight ring 8, addressing ~20 -> ~70-90. Use a single `gacc` (no `ga`/`gb` split) to stay clear of the cap.

## Weight staging: unchanged shape, 20 slots, one per warp
The block still owns tiles `blockIdx.x*20 .. +19`; warp w reads slot w. Staging: `ti = min(blockIdx.x*20 + (tid>>5), ntiles-1)`, `dst = wsm + stage*10240 + (tid>>5)*512 + (tid&31)*16`, `src = packed_w + ((size_t)gg*ntiles + ti)*512 + (tid&31)*16`, one `cp.async` per thread (640 x 16 B per chunk). Warp w's read: `uint4 q = *(const uint4*)(ws + (t>>1)*128 + gr*16)` with `ws = wsm + stage*10240 + w*512`.

## MUST STAY IDENTICAL
`packed_w`/`packed_s` layouts and repack kernels; `xs[3][32][264]` (3 stages of 256 k, 50,688 B); 4 weight stages of 10,240 B (91,648 B dynamic, attribute kept); `cp_wait<0>`; one `cp_commit()` and one `__syncthreads()` per pair; the copy bodies (2 x `cp.async` per staging thread for x on threads < 512, 1 for weights); the epilogue mapping (with 1 n-tile: `c0/c1` -> row `rowB + 16*mt + gr`, `c2/c3` -> `+8`, columns `colBase + 2*m`); `okW = (colBase + 8 <= n)` with the safe-column redirect for the weight load (last block: n = 11008 = 68*160 + 128, warps 16..19 of block 68 are out of range - predicate, never branch out); every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`; no early return; the literal kernel name `w4a16_gemm_kernel`; both interface signatures; `m` unused. Do not change the pipeline depth, the commit groups, the wait level or the stage arithmetic.

## Verify and report
Instructions per SM-chunk <= 2,800 (from 3,554); `LDSM.16.M88.4` = 320 per SM-chunk (double round 22's 160 - expected); `HMMA` = 320; `LDS.128` = 80 per SM-chunk (half of 160 - expected); dequant total (LOP3+SHF+HADD2) ~1,000; `registers_per_thread` <= 102 with zero local-memory spills; `dram__bytes_read.sum` still far below 22 MB (the L2 window must survive); harness time must beat 33.4 us.

## PITFALLS
- Six of the last eleven rounds lost a submission to an arithmetic or stage slip. The only structural changes here are the warp mapping and the accumulator/mma shapes; diff the mma operand order and the fold expressions against round 22 and confirm every output element is still (row, column) = (`rowB + 16*mt + gr` (+8), `colBase + 2*m`).
- The two `ldm_x4` addresses must be exactly 16 rows apart (`16 * XS * 2` bytes with XS = 264) and both use the same `lrow`/`lcol` lane mapping as round 22.
- If `registers_per_thread` exceeds 102 the launch loses warps: check it before anything else.
- If `mio_throttle` becomes the top stall and the time does not improve, report the numbers in your summary instead of adding another change.
