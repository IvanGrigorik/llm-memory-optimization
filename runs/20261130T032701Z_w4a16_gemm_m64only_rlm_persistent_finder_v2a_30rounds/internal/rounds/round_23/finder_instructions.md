
GOAL: remove the last global-load dependency from the inner loop by staging the scales in shared memory. Base = round 22 (round 16's kernel, the fastest). Round 22 profiles at 33.6 us / 77,819 cycles: DRAM 77.9 %, L1 47 %, tensor 27 %, 20 warps, IPC 1.56, and the stall mix is math_pipe_throttle 4.78, **long_scoreboard 2.05**, mio_throttle 1.78, barrier 1.15, wait 1.09 - long_scoreboard is 15.5 % of the 13.25 warp-cycles per issued instruction. In the steady-state loop the ONLY global load that feeds a register is the scale `__ldg` (2 per pair per warp, `LDG.E.CONSTANT` 40 per SM-chunk); every other global access is `cp.async` into shared, which cannot cause a scoreboard stall. ptxas sinks those two loads close to the folds, so the warp waits on DRAM/L2 for a value that is only 640 B per pair per block. Stage the scales with `cp.async` next to the weights and read them with `LDS` - a 30-cycle shared access with a pair of slack instead of a 600-cycle global one.

## The change (confined to the copy path, the scale read, and the shared-memory size)

1. **Extra shared region for the scales.** Enlarge the dynamic allocation by `2 * 640 = 1,280` bytes: `DYN = 91,648 + 1,280 = 92,928`, and update the `cudaFuncSetAttribute(..., 92928)` value. Layout: stage s (s = pair & 1) at byte offset `91648 + s * 640`; inside a stage, group 0 occupies bytes 0..319 and group 1 bytes 320..639, each holding the block's 160 columns of `packed_s` for that 128-k group, i.e. `packed_s[(size_t)(2p + g) * n + colBlock + j]` for j = 0..159, where `colBlock = blockIdx.x * 160`.

2. **Stage them with the weight copies** (same commit group, so `cp_wait<0>` at the top of the next pair covers them): in the block that issues the copies for pair p+1, add
```
if (tid < 40) {
    const int g  = tid / 20;              // 0 or 1
    const int off = (tid % 20) * 16;      // bytes
    cp_async16(smem_u32(ssm_base + (p1 & 1) * 640 + g * 320 + off),
               packed_s + (std::size_t)(2 * p1 + g) * n + colBlock + off / 2);
}
```
`p1 = p + 1`; guard the whole block with the existing "p+1 < npair" predicate, keep the `cp_commit()` unconditional. `colBlock` is a multiple of 160 halves = 320 B, so the source is 16-B aligned (packed_s itself is at least 16-B aligned).

3. **Read the scales from shared instead of `__ldg`.** Replace the four `__ldg` half2 loads at the top of the pair with, for g = 0 (chunk A) and g = 1 (chunk B) and nt = 0,1:
```
const __half2 h = *reinterpret_cast<const __half2*>(ssm + (p & 1) * 640 + g * 320
                    + (8 * wg + 8 * nt + 2 * mi) * 2);      // halves -> bytes
float2 f = __half22float2(h);   // sx[nt] = f.x, sy[nt] = f.y   (same mapping as now)
```
where `wg = warp - 10 * (warp >= 10)` and `mi = lane & 3` are the values round 22 already uses. Eight distinct 4-B values per warp (4-lane broadcast) = one 32-B shared read, no bank conflict. Keep the same variable names and the same fold positions; only the load source changes.

4. Delete the four `__ldg(packed_s + ...)` lines and any pointer (`sp`) that only served them.

## MUST STAY BIT-IDENTICAL
Everything else, byte for byte, from round 22: 640 threads / 20 warps (2 row groups x 10 column groups), `grid(ceil(n/160), 2)` = 138 blocks, 32 rows x 160 columns per block, 16 rows x 16 columns per warp, `xs[3][32][264]`, the 4 x 10,240 B block-shared weight stages, `cp_wait<0>`, one `cp_commit()` per pair, one `__syncthreads()` per pair, the 20-slot weight staging, the sub-batch macros (LDS.128 / dequant / ldm_x4 / mma order), `deq_pair`, the `fmaf(sx, ga+gb, acc)` folds and their positions, the epilogue, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, and the host-side L2 window code (keep it, it is harmless). Do not change any addition, multiplication or rounding, and do not touch the weight pipeline, the stage arithmetic or the commit/wait structure.

## Verify and report
`long_scoreboard` <= 0.6 (from 2.05); `LDG.E.CONSTANT` ~0 in the loop; instructions per SM-chunk <= 3,554 (the 40 staging instructions replace 40 loads); `LDSM` 160, `HMMA` 320, `LDS.128` 160 per SM-chunk unchanged; `registers_per_thread` <= 102, zero spills; `Elapsed Cycles` <= 76,000 (from 77,819); `dram__bytes_read.sum` ~22.7 MB (the 640 B per pair per block of scales is L2-resident). Target 30.5-31 us.

## PITFALLS
- The scale stage index must be the pair parity (`p & 1`), and the staged data must be for the pair being computed: stage at pair p for pair p+1, read at pair p+1. Hand-trace p = 0, 1, 14, 15 (what is staged, what is read, whether the guard skips the staging but not the commit).
- `packed_s` layout is `packed_s[(size_t)gg * n + c]`; the source offset must be `(2p+g)*n + colBlock + j` in HALVES, and the shared offset in BYTES - do not mix the two (this is the most likely bug).
- The block's 160 columns start at `blockIdx.x * 160`; in the last block only 128 columns are valid, so the staged 160 halves read up to 32 halves past the row end - still inside `packed_s` (the next row), so no out-of-bounds access, and those lanes' results are predicated off by `okW`. Do not "fix" it with a conditional copy that would break the uniform commit.
- Keep the `p+1 < npair` guard on the copies and the unconditional commit, exactly as round 22 has it.
- Do not enlarge the weight ring or change the wait level: rounds 17 and 19 each lost 4 us doing that.
