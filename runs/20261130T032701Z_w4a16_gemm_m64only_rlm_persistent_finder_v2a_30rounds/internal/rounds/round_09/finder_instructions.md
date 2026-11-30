
GOAL: cut the non-GEMM instruction overhead, which the SASS shows is now two thirds of the work. Round 8 (33.7 us, 87.9k cycles) issues 3,296 instructions per SM per 128-k chunk, of which only ~1,160 are the real work (per warp-chunk: 32 HMMA, 16 LDSM, 32 LOP3 + 32 HADD2 + 32 SHF for dequant, 4 LDS.128, 16 FFMA for the scale fold). The remaining ~2,100 per SM-chunk are address arithmetic and loop control: 361 unlabelled, 369 extra LOP3 (masking/shifting addresses), 90 `T`, 80 IMAD.U32, 42 IMAD, 41 UP1, 39 UIMAD, 26 UISETP, 25 UIADD3, 25 USHF, 22 IMAD.MOV, 22 LDGDEPBAR, plus the copy loops. Warps are latency-bound (`Warp Cycles Per Issued Instruction` 9.68, IPC 1.02, DRAM 77.6 %), so every instruction removed is time. Keep round 8's proven structure and delete the overhead; also give the HMMA chain more ILP.

## Keep unchanged
Everything structural: 320 threads / 10 warps, `grid(ceil(n/160), 2)` = 138 blocks, block = 32 rows x 160 cols, warp = 2 m-tiles x 2 n-tiles (rows 0..31, columns `blockIdx.x*160 + 16*w`), `xs[3][32][264]` + 4 x 10,240 B warp-private weight stages (91,648 B dynamic, opt-in kept), `cp_wait<1>`, one `cp_commit` per chunk, barrier only on even chunks, `deq_pair`, the mma/fragment conventions, the fp32 per-128-k scale fold, the epilogue, `packed_w`/`packed_s` layouts and the repack kernels, the literal kernel name `w4a16_gemm_kernel`, both interfaces, `m` unused, `okW = (colBase + 16 <= n)` with the safe-column redirect.

## 1. Unroll the chunk loop by 2 so the stage parity is static

```
for (int gp = 0; gp < 16; ++gp) {          // 16 pairs of 128-k chunks
  const int st  = gp % 3;                   // x stage read by chunk 2*gp and 2*gp+1
  const int nst = (gp + 1) % 3;             // x stage written for pair gp+1
  ... chunk A = 2*gp   : barrier + cp_wait<1> + copy pair gp+1 + weight chunk 2*gp+3 + 8 k-steps at stage st, half-offset 0
  ... chunk B = 2*gp+1 : cp_wait<1> (no barrier) + weight chunk 2*gp+4 + 8 k-steps at stage st, half-offset 128
}
```
No `(gg&1)`, no `(gg>>1)%3` and no conditional barrier inside the body; `gp % 3` is computed once per pair. Prologue: weight chunks 0..2 and x pairs 0..1, as in round 8.

## 2. Pointer-increment addressing (hoist every invariant out of the loop)

- ldmatrix: keep one `unsigned int abase` and index it as `abase + st*XSB + half*256 + 32*kstep` where `half` is 0 for chunk A and 128 for chunk B (a compile-time constant after the unroll). Do not recompute `abo` with shifts and modulos.
- weights: precompute per lane, before the loop, `const uint4* wsrc = (const uint4*)(packed_w + ((std::size_t)0*ntiles + ti)*512 + (lane&15)*16);` with `ti = min(blockIdx.x*20 + 2*w + (lane>>4), ntiles-1)` hoisted, and advance it by `ntiles*32` uint4 per chunk (one `IADD` on a 64-bit pointer, no `IMAD.WIDE` of a recomputed index). Shared destinations: precompute `unsigned int wdst[4]` once (`wsm_u32 + s*10240 + (2*w + (lane>>4))*512 + (lane&15)*16`, s = 0..3) and select with the stage index instead of recomputing the arithmetic.
- x: precompute `unsigned int xdst[3]` (one per stage) and a single global source pointer `const __half* xsrc` that you advance by `256` halves per pair. No per-chunk `(row0+r)*k + koff + j` recomputation.

## 3. Replace the x copy loop with a static 4-step schedule

Round 8 copies with `for (i = tid; i < 1024; i += 320)`, i.e. 3 or 4 iterations with full address recomputation and a divergence check. Use instead: **threads 0..255 copy 4 chunks each with static offsets**, threads 256..319 only commit.
```
if (tid < 256) {
  // item index i = tid + 256*u, u = 0..3  ->  r = tid>>5 (+8 per u), j = (tid&31)*8
  cp_async16(xdst[nst] + (tid>>5)*XSB_H,      xsrc + (tid&31)*8);
  cp_async16(xdst[nst] + (tid>>5 + 8)*XSB_H,  xsrc + 8*k + (tid&31)*8);
  cp_async16(xdst[nst] + (tid>>5 +16)*XSB_H,  xsrc + 16*k + (tid&31)*8);
  cp_async16(xdst[nst] + (tid>>5 +24)*XSB_H,  xsrc + 24*k + (tid&31)*8);
}
cp_commit();
```
(`XSB_H` = 264 halves in bytes = 528; the four global offsets differ by `8*k` halves, so three of them are a constant offset from the first - hoist them.) Weight copy: the existing 2 static `cp.async` per lane, but with the hoisted pointers from section 2.

## 4. Split the accumulators for HMMA ILP

Per warp-chunk the 32 HMMA form only 4 dependency chains (one per (mt,nt) accumulator) of depth 8. Add a second set: `float gacc2[2][2][4]`, use `gacc` for k-steps 0..3 and `gacc2` for k-steps 4..7 (8 chains of depth 4), and fold both at the group boundary:
```
acc[mt][nt][i] = fmaf(s, gacc[mt][nt][i] + gacc2[mt][nt][i], acc[mt][nt][i]);  gacc[...] = gacc2[...] = 0.f;
```
That is +16 registers (round 8 used 96; stay <= 160, verify no spills) and +32 fp32 adds per warp-chunk, and it halves the longest HMMA chain. The fp32 add of two partial sums is exact enough (fp32 partials, fp16 tolerance sum|x*w|/1024 - no risk).

## Expected and how to check
Per SM-chunk instructions should fall from ~3,296 to ~2,300-2,500 (the copy loops, the address LOP3s and the loop control go away), barrier and wait stalls stay low, and DRAM throughput must stay above 77 %. Target 27-30 us (1.15-1.25x).

## PITFALLS
- Round 6 lost a submission to a stage-rotation bug: keep stage indices as explicit `% 3` / `% 4` expressions of `gp`; never an incrementing counter that can drift. Hand-trace pair 0, 1, 2 and 15 before submitting (which stage is read, which is written, which weight chunk is prefetched).
- Do not change `xs[3][32][264]`, the 4 weight stages, the chunk size, or the warp tile: this round only removes instructions.
- The 256-thread copy schedule must cover all 1024 x chunks: `tid>>5` in 0..7 plus 0/8/16/24 covers rows 0..31 and `tid&31` covers all 32 eight-half groups. Verify with a scalar reference before submitting (wrong output is the likely failure mode here).
- Keep `acc`/`gacc`/`gacc2` zeroed before the k loop and `"+f"` on all four mma operands; do not multiply fp16 weights by the scale.
- Every warp must still execute every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`; only the copies themselves are predicated on `tid < 256`.
