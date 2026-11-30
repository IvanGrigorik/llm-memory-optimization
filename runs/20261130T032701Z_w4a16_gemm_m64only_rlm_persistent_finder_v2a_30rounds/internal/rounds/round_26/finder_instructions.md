
GOAL: delete the 640 `HADD2` instructions per SM-chunk that round 23 spends converting the dequantised nibbles. Base = round 23 (the fastest kernel: 31.3-31.7 us profile / 46.08 us harness / 116.99x). Round 25 (bookkeeping-only cleanup, -115 instructions) measured no gain, and the profile of both rounds is unambiguous about what is left: `math_pipe_throttle` 5.18 of 13.55 warp-cycles per issued instruction is the top stall, ALU pipe 30.8 %, tensor 27.3 %, LSU 38 %, DRAM 83.6 % (22.68 MB = the compulsory weight stream). Per SM per 128-k chunk the ALU work is LOP3 687 + SHF 641 + **HADD2 640** - the HADD2 is one third of the dequant and is pure offset removal (`half2(1024+n) - 1032`). Remove it entirely by keeping the +1024 offset in the weights and subtracting its effect exactly, once per 128-k group, using a tensor-core row-sum of x. This is a 18 % instruction cut on the pipe that is currently the bottleneck.

## The arithmetic (verify this reasoning before coding)

`lop3(0xEA)` with the OR constant `0x64006400` already produces `half2(1024+n0, 1024+n1)` where n = the raw nibble (0..15) and `half(1024+n)` is exact in fp16. Today `deq_pair` subtracts 1032 (`sub.f16x2`) to get `(n-8)`.

Instead, feed the mma the raw `half2(1024+n)` and correct in fp32:
```
sum_k x[r][k] * (1024 + n[c][k]) = sum_k x[r][k]*n[c][k] + 1024 * X[r][gg]
X[r][gg] = sum over the group's 128 k of x[r][k]
```
so per group and per output: `y[r][c] += scale[c][gg] * ( G[r][c] - 1024 * X[r][gg] )`, where `G` is what the tensor core accumulated.

Precision (do not deviate from it): every product `x*(1024+n)` is exact in fp32 (11+11 bits), the sum is accumulated in fp32 as now, and the correction is applied in fp32 before the fp16 store. The cancellation costs `ulp(1024*|sum x|) ~ 6.7e-4*|x|` while the tolerance is `sum|x*w|/1024 ~ |x|`, i.e. a ~1000x margin, and it is scale-invariant in x. Do NOT move any part of this into fp16.

## The changes

1. **`deq_pair`**: drop the `sub.f16x2` and return the `lop3` result directly (one instruction instead of two). Rename it `deq_pair_raw` so no stale call site keeps the old semantics.

2. **A constant ones B fragment** (hoisted, 2 registers): `const unsigned int ones_b[2] = {0x3C003C00u, 0x3C003C00u};` (half 1.0 twice).

3. **Row sums from the tensor core** (no shared memory, no extra barrier, no extra loads): per chunk, keep a dedicated fp32 accumulator `float Xacc[4] = {0,0,0,0};` and per k-step issue ONE extra mma with the A fragment you already loaded and `ones_b` as B:
```
mma16816(Xacc, a, ones_b);       // c0,c1 = sum_k A[gr][k]; c2,c3 = sum_k A[gr+8][k]
```
That is 8 extra mma per warp per chunk (160 per SM-chunk), placed right after the existing two mma of that k-step so it reuses `a` from registers. After the 8 k-steps of the chunk: `Xlo = Xacc[0]` (row gr) and `Xhi = Xacc[2]` (row gr+8); c1/c3 are duplicates, ignore them. Reset `Xacc` to zero for the next chunk.

4. **The fold** (same positions: after sub-batch 3 for chunk A, after sub-batch 7 for chunk B), with `sx[nt]`, `sy[nt]` as today and two extra hoisted values per column:
```
const float sx1024[2] = {sx[0]*1024.f, sx[1]*1024.f};
const float sy1024[2] = {sy[0]*1024.f, sy[1]*1024.f};
acc[nt][0] = fmaf(sx[nt], gacc[nt][0], fmaf(-sx1024[nt], Xlo, acc[nt][0]));
acc[nt][1] = fmaf(sy[nt], gacc[nt][1], fmaf(-sy1024[nt], Xlo, acc[nt][1]));
acc[nt][2] = fmaf(sx[nt], gacc[nt][2], fmaf(-sx1024[nt], Xhi, acc[nt][2]));
acc[nt][3] = fmaf(sy[nt], gacc[nt][3], fmaf(-sy1024[nt], Xhi, acc[nt][3]));
```
`Xlo`/`Xhi` are the values for the chunk being folded (chunk A's Xacc for the first fold, chunk B's for the second). Keep the `ga`/`gb` split exactly as it is - only the fold expression changes.

## MUST STAY BIT-IDENTICAL (round 23 verbatim apart from the above)
640 threads / 20 warps (2 row groups x 10 column groups), `grid(ceil(n/160), 2)` = 138 blocks, 32 rows x 160 columns per block, 16 rows x 16 columns per warp, `xs[3][32][264]`, the 4 x 10,240 B weight stages, the 1,280 B shared scale stage (DYN = 92,928, `cudaFuncSetAttribute` kept), the sub-batch macros' load/dequant/ldm_x4/mma order, the `packed_w`/`packed_s` layouts and repack kernels, one `cp_commit()` and one `__syncthreads()` per pair, `cp_wait<0>`, `okW = (colBase + 16 <= n)` with the safe-column redirect, the epilogue, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused. Do not change the pipeline depth, the commit groups, the wait level, the stage counts or the copy placement (rounds 17, 19, 21, 24 each lost 2-6 us doing that).

## Verify and report
`HADD2` per SM-chunk ~0 (was 640); instructions per SM-chunk <= 3,000 (from 3,532); `HMMA` 480 per SM-chunk (320 + 160 row-sum); ALU pipe <= 24 %; `math_pipe_throttle` <= 3.5; tensor pipe <= 42 %; `registers_per_thread` <= 102 with zero spills; `Elapsed Cycles` <= 74,000 (from 79,690); DRAM throughput >= 85 %; `dram__bytes_read.sum` unchanged ~22.7 MB. Target 29.5-30.5 us.

## PITFALLS
- The `1024*n` cancellation is the only numerical change in 10 rounds that is allowed to alter the last bits: it must stay in fp32 end to end, and the correction must use the SAME chunk's row sums as the accumulator it corrects (a chunk-A/chunk-B mix-up gives a wrong result that still passes a casual look).
- `Xacc` must be zeroed at the start of every chunk (8 mma per chunk, not 16).
- The row-sum mma must use the same A fragment as the k-step it accompanies (so it must be issued after the `ldm_x4` of that k-step and before the fragment is overwritten by the next sub-batch's refill).
- If the checker rejects this (a 1-ulp style failure), do NOT try to patch the rounding: revert to round 23 verbatim and say so in your summary. Round 23 remains the fallback kernel.
- Keep `#pragma unroll 1` on the pair loop and keep every other instruction in place; this round adds 160 mma and 160 fma and removes 640 HADD2, nothing else.
