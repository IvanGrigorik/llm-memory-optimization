
GOAL: keep round 9's (repaired) inner loop but give the SM two warps-rich blocks instead of one. Round 9: 35.46 us, 92,994 cycles, DRAM 73.7 %, L1 33 %, tensor ~25 %, `Issued Warp Per Scheduler` 0.23, stalls math_pipe_throttle 3.18 + long_scoreboard 2.06 + barrier 1.35 + wait 1.27 of 10.62 warp-cycles per issued instruction, 9.76 active warps/SM. Nothing is saturated except DRAM: at 23.8 MB / 35.5 us the kernel moves only 670 GB/s of the ~960 GB/s peak. It is latency-bound with 10 warps and one barrier per SM. Fix by splitting k: two blocks per SM, each covering half of k for all 64 rows and the same 160 columns, so 20 warps/SM (2 blocks x 10), each block has its own barrier and its own copy stream, and the partial sums are combined with half2 atomics. Weight DRAM traffic does not change (each block reads its own half of k exactly once); x is read twice but stays in L2 (704 KB).

## 1. prepare_w4a16_weights: UNCHANGED
Keep round 5/9's layout bit-for-bit: `((gg*ntiles + ti)*512) + t2*128 + gr*16` with `gg` the GLOBAL 128-k chunk index (0..31), nibble-pair interleave, `packed_s[gg*n + c]`, same repack kernels.

## 2. Launch: split k in two

`dim3 grid((n + 159)/160, 2, 2)` = 69 x 2 x 2 = **276 blocks**, `blockDim = 320`, `__launch_bounds__(320, 2)`.
- `kh = blockIdx.z`; the block covers k in `[kh*2048, kh*2048 + 2048)` = 16 chunks of 128 (global chunk `gg = 16*kh + g`, `g = 0..15`).
- rows and columns unchanged: rows `32*blockIdx.y` .. +31, columns `blockIdx.x*160 + 16*w`, `w = threadIdx.x>>5` (0..9); warp tile unchanged: 2 m-tiles x 2 n-tiles, `acc[2][2][4]`, `deq_pair`, `ldm_x4`, `mma16816`, the fp32 per-128-k scale fold, `okW = (colBase + 16 <= n)` with the safe-column redirect.
- x pointers: `xbase = x + (rowB + r)*k + kh*2048`, chunk offset `g*128`.

## 3. Shared memory: 2 weight stages (this is what buys the second block)

- x: `__shared__ __half xs[3][32][136]` (26,112 B, static; row stride 136 halves keeps cp.async 16-B aligned and ldmatrix conflict-free - do NOT use round 8/9's 264-half double-width unit, it does not fit two blocks).
- weights: dynamic `2 * 10,240 = 20,480 B`, warp-private (warp w stages its own two tiles, as in round 9: 2 x 16 B per lane per chunk). Total 46,592 B <= 50,688 B, so `Block Limit Shared Mem = 2`. Keep the `cudaFuncSetAttribute(..., DYN = 20480)` opt-in (harmless) or drop it.
- Pipeline per chunk: issue the copies for chunk `g+1` into stage `(g+1)&1` and the x tile for chunk `g+1` into x stage `(g+1)%3`, one `cp_commit()`, then `cp_wait<1>()`, then `__syncthreads()`, then compute chunk `g` from weight stage `g&1` at x half-offset 0 (x is 128 k per stage now: `abo = smem_u32(&xs[(g)%3][lrow][lcol])`). Prologue: copies for chunks 0 and 1, two commits.
- Keep round 9's `__syncwarp()` discipline exactly: before any lane's cp.async overwrites weight bytes that other lanes of the same warp read, order the warp (round 9's racecheck failure came from dropping this).

## 4. Register budget: single accumulator set

`__launch_bounds__(320, 2)` gives 102 registers/thread (round 9 used 108). **Revert the split ga/gb accumulators to one `float gacc[2][2][4]`** (32 fma per chunk instead of 16, and the 32 HMMA per warp-chunk form 4 chains of depth 8 - accept that; the second block supplies the latency hiding instead). Target <= 100 registers, no spills. If the compiler still spills, cut the `uint4 q` liveness (load per k-step pair instead of batching 4 k-steps) before touching anything else.

## 5. Epilogue: split-k combine with half2 atomics

- In `launch_w4a16_gemm`, once per call (not per block): `cudaMemsetAsync(y, 0, (size_t)m*n*sizeof(__half), stream);` before the kernel (1.4 MB, ~3 us) and launch the kernel with the 3-D grid. Keep the interfaces and the literal kernel name `w4a16_gemm_kernel`.
- Kernel epilogue, replacing the plain store:
```
if (okW) {
  for mt, nt:
    const std::size_t r_lo = (rowB + 16*mt + gr)*ns, r_hi = r_lo + 8*ns;
    const std::size_t cc = colBase + 8*nt + 2*mi;
    atomicAdd(reinterpret_cast<__half2*>(y + r_lo + cc), __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]));
    atomicAdd(reinterpret_cast<__half2*>(y + r_hi + cc), __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]));
}
```
`atomicAdd(__half2*)` exists on sm_89 and is 4-B aligned here (`cc` is even). 16 atomics per warp = 16,384 per block, 4.5M total, all distinct addresses (the two k-halves of the same (row, col) collide exactly once). Rounding: two half-rounded partials instead of one - the tolerance is sum|x*w|/1024 and each partial is a half of the sum, so this is well inside it; do not compensate.

## Keep unchanged
`deq_pair`, mma/fragment conventions, `packed_s`, both interface signatures, `m` unused, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the last block's predication.

## How to verify (profile)
`Achieved Active Warps Per SM` ~20, `Block Limit Shared Mem` = 2, `Block Limit Registers` >= 2, `registers_per_thread` <= 100, no local-memory spills, DRAM throughput above 80 %, `dram__bytes_read.sum` ~23.8 MB (x re-read from L2, not DRAM). Target 26-29 us including the memset.

## PITFALLS
- Round 9 burned three submissions: keep every stage index an explicit `% 3` / `& 1` of the local chunk index and hand-trace g = 0, 1, 2 and g = 15 (which stage is read, which is written, which weight chunk is prefetched) before submitting.
- The global chunk index `gg = 16*kh + g` must be used for BOTH `packed_w` and `packed_s` addresses, and for nothing else; the x address uses the local `g`.
- Do not exceed 50,688 B of shared per block or the second block disappears and the round is pointless. x must stay 3 stages of 128 k.
- Do not drop the `__syncwarp()` before the weight stage reuse (racecheck) and do not drop `cudaMemsetAsync` (the atomics accumulate).
- If the profile shows `Block Limit Registers` = 1, fix registers before anything else: no split accumulators, fewer live `uint4`s.
