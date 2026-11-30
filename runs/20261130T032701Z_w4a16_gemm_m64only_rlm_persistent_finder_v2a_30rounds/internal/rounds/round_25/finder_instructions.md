
GOAL: trim the address/loop overhead from round 23 without touching scheduling, staging or arithmetic. Base = round 23 (the fastest kernel: 31.68 us profile / 46.08 us harness / 116.99x). Round 24's L2 prefetch is a proven regression (37.4 us; L2 sectors 3.22M -> 4.27M, +33 %) - do not reintroduce it, and delete nothing else from round 23.

Round 23 issues 3,532 instructions per SM per 128-k chunk. Besides the irreducible core (LOP3 687 + SHF 641 + HADD2 640 dequant, HMMA 320, LDSM 160, LDS.128 160, FFMA 160, LDS 40 scales) there are ~240 instructions of pure bookkeeping per SM-chunk: IMAD 46, IADD3 46, ISETP 41, `T` 30, UIADD3 30, IMAD.SHL 25, UMOV 22, plus 119 unlabelled. Remove them with pointer-increment addressing. That is the whole round.

## What to change (index expressions only)

1. **Stage offsets as advanced registers.** Today the pair body selects between literals with `par ? wd1 : wd3` etc. and recomputes `xrd/xwr` with a modulo-ish wrap. Replace with six `unsigned int` variables computed once before the loop and advanced at the end of each pair by a fixed `+=`:
```
unsigned int wS0, wS1;   // shared byte offsets of the weight stages read by this pair
unsigned int wW0, wW1;   // ... written for the next pair
unsigned int xR, xW;     // shared byte offsets of the x stage read / written
```
Initialize: `wS0 = 0; wS1 = WSB; wW0 = 2*WSB; wW1 = 3*WSB; xR = 0; xW = XSB;` and at the end of the pair body:
```
wS0 += 2*WSB; if (wS0 >= 4*WSB) wS0 -= 4*WSB;   // same wrap for wS1, wW0, wW1
xR  += XSB;   if (xR  >= 3*XSB) xR  -= 3*XSB;   // same for xW
```
(This is exactly the arithmetic round 23 performs, expressed as increments; it removes the `par` selects, the ULOP3/UISETP/UMOV pairs and the IMAD.SHLs. Keep the `if (...) -=` form, not `%`, so ptxas emits a predicated subtract rather than a modulo.)

2. **Global pointers as advanced registers.** Keep exactly one `const char* wsrc` (weights), one `const __half* xsrc` (x source) and one `const __half* ssrc` (scales) for the staging code, each advanced by a constant at the end of the pair (`wsrc += 2*ntiles*512`, `xsrc += 256`, `ssrc += 2*n`). Compute the two per-thread derived pointers (`+wstride`, `+16*k`) once before the loop and derive the per-pair addresses with `+=` on those too, not with multiplications inside the loop.
3. **Hoist the per-thread constants out of the loop**: `ti` (the clamped tile index `min(blockIdx.x*20 + warp, ntiles-1)`), the three shared destination bases, the scale staging address, `lrow/lcol`-derived ldmatrix base, and the `okW`/`csb` values. Round 23 already hoists most of these - make sure *nothing* with `blockIdx`/`threadIdx` is recomputed inside the pair loop.
4. **Delete the dead host-side L2 access-policy-window block** from `launch_w4a16_gemm` (it had no measurable effect: round 22 read exactly 22.68 MB from DRAM, identical to round 16) and keep the single `cudaFuncSetAttribute(..., 92928)` guard. Removing it shortens the host path per call; do not change anything else in the launch.

## MUST STAY BIT-IDENTICAL (round 23 verbatim, apart from the above)
640 threads / 20 warps (2 row groups x 10 column groups), `grid(ceil(n/160), 2)` = 138 blocks, 32 rows x 160 columns per block, 16 rows x 16 columns per warp, the dynamic shared layout (x 50,688 B at offset 0, 4 weight stages of 10,240 B at 50,688, the 1,280 B scale stage at 91,648; DYN = 92,928), the sub-batch macros with their exact load/dequant/ldm_x4/mma order, `deq_pair`, the `fmaf(sx, ga+gb, acc)` folds and their positions, the scale `LDS` read, the epilogue, `okW = (colBase + 16 <= n)` with the safe-column redirect, one `cp_commit()` and one `__syncthreads()` per pair, `cp_wait<0>`, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, and the repack kernels in `prepare_w4a16_weights`. **Do not reorder any load, dequant or mma; do not change the pipeline depth, the commit groups, the wait level or the stage counts** (rounds 17, 19, 21 and 24 each lost 2-6 us doing that).

## Verify and report
Instructions per SM-chunk <= 3,350 (from 3,532); `LDSM` 160, `HMMA` 320, `LDS.128` 160, `LDS` 40 per SM-chunk unchanged; `registers_per_thread` <= 102 with zero local-memory spills; `Elapsed Cycles` <= 78,000 (from 79,690); DRAM throughput >= 82 %; `dram__bytes_read.sum` ~22.7 MB; `lts__t_sectors.sum` back to ~3.22M (if it rises, a pointer is wrong). Target 31.0-31.5 us, i.e. no regression and a small gain.

## PITFALLS
- This is an indexing refactor of a kernel that took 23 rounds to stabilise: if an edit would change *when* anything is loaded or computed, skip it. Diff against round 23 and confirm that every change is either an address expression, a loop-invariant hoist, or the deletion of the host L2 block.
- The wrap `if (v >= N) v -= N` must produce the same stage sequence as round 23's expressions; hand-trace pairs 0, 1, 2, 3, 14, 15 (which stage is read, which is written) before submitting.
- Keep the `min()` clamp on the tile index and the `gp + 1 < npair` guard on the copies exactly as they are; only their operands may become registers.
- If instruction count does not fall, report the number instead of chasing it with further edits.
