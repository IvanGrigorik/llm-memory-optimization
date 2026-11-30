
Round 8 (0.1048 ms) confirms the trend: cp.async is the wrong tool for this kernel. Its staging lines show 2.6x excess shared wavefronts (1.85M actual vs 0.70M ideal, and 0.92M vs 0.35M) and it raised instructions to 12.4M, while `cp.async.wait_group` keeps long_scoreboard at 43.7% and barrier at 33.9%. Round 7's own numbers point the other way: its instruction/LSU diet worked (issued instructions 10.91M -> 9.94M, shared wavefronts 9.60M -> 7.12M, shared-store bank conflicts 1.45M -> 0.125M, mio_throttle 39.5% -> 5.7%, registers 68 -> 58) and only its load path regressed (long_scoreboard 9.1% -> 47.8%). Round 6, which used register-prefetched LDG + STS, is still the fastest at 0.0817 ms.

BUILD ON ROUND 7 AND CHANGE EXACTLY ONE MECHANISM: put the x staging back on register-prefetch LDG + STS (round 6's `fetch()` / `publish()`), keeping every other round-7 improvement. Do not use cp.async anywhere, do not use wait_group, do not split k, do not use named barriers, do not change KC (keep 128), the grid (n/32), the 256-thread block, or __launch_bounds__(256,3).

Per-chunk order (KC = 128, two barriers, single-buffered shared - this is the round 6/7 ordering that measured best):
  __syncthreads();                       // chunk kc-1's compute finished reading sA/sB
  publish();                             // 4 x STS.128 of x into sA + 2 x STS.128 of deq(pw) into sB
  __syncthreads();                       // tile visible to the whole block
  fetch();                               // 4 x LDG.128 of x for chunk kc+1 + 2 x LDG.32 weight words
  compute the 8 k16 steps                // 8 ldmatrix.x4 + 16 mma cover the LDG latency
  scale fold: acc += tmp * ss (fp32)     // KC = 128 = exactly one scale group

Details, all taken from round 6's working code:
- Registers: `uint4 q0a, q0b, q1a, q1b;` hold the next chunk's x (4 x 16 B), `unsigned int pw0, pw1;` hold the next chunk's two weight words. That is 18 live registers; round 7 uses 58, so you have room up to ~72 - if the compiler reports > 72, drop the double-buffered fragment sets (a/na, b/nb) to a single set and put one ldmatrix A + one ldmatrix B immediately before each pair of mma.
- fetch() must issue all 6 LDGs before any use, and the two weight words must stay 1 chunk ahead (`pw0 = pwp[0]; pw1 = pwp[8];` with the clamped index `min(kc+1, NC-1)`, no branch). Keep the v0/v1 predicates (row < m) that clamp the x load address to row m-1 and skip the corresponding STS in publish(); this is what keeps rows >= m correct without a pre-zeroing loop. Alternatively keep round 6's `if (v0)` guards exactly as they were.
- Keep round 7's conflict-free staging map: `xpart = lane & 7` with the second 16 B unit at `xpart*8 + 64` halves, i.e. 8 consecutive lanes write one contiguous 128 B run of one padded row of sA; that is what produced the 0.125M residual conflicts. Keep `wcol = t >> 3`, `wq = t & 7`, and the two STS.128 at `&sB[wcol][8*wq]` and `&sB[wcol][8*wq + 64]`.
- Keep the shared row strides 136 (sA and sB) and do not touch the ldmatrix address formulas or the B operand pairing {b0,b1} / {b2,b3} from round 6.
- Keep round 7's named fragment register sets and its fully unrolled 8-step ldmatrix+mma sequence (no runtime-indexed fragment arrays).
- Keep the byte_perm + `sub.rn.f16x2` dequant, `mma_init` (zero C) on the first chunk of each group, the fp32 group scale fold, the epilogue, `prepare_w4a16_weights`, the fallback kernel and the literal kernel name.
- ONE small extra: store the scales as `__shared__ float ss[33][33]` indexed `[group][column]` so that `ss[g][scol]` and `ss[g][scol+1]` are adjacent and each lane loads them with ONE 64-bit shared load (2 loads instead of 4 per group). Fill it as `ss[g][sc] = __half2float(packed_s[(col0+sc)*ngrp + g])` with `sc = t & 31`, `g = t >> 5` stepping by 8 - the global read stays coalesced per column and the extra column of padding keeps the reads conflict free.

NUMERICS unchanged: sB holds the exact integer (q-8) in FP16, tmp[] accumulates one 128-k group in fp32, acc += tmp*scale in fp32, one final __float2half_rn. Never fold the scale into the FP16 weight.

CHECK BEFORE FINISHING: issued instructions <= 10.0M, Registers Per Thread <= 72, Local Memory Spilling Requests = 0, Block Limit Shared Mem >= 3, dram__bytes_read.sum ~23.8 MB, and in the profile long_scoreboard must be back near 10% with mio_throttle still near 6% - that combination is the point of the round. Expected 71.6 us (round 6) -> 55-62 us.
