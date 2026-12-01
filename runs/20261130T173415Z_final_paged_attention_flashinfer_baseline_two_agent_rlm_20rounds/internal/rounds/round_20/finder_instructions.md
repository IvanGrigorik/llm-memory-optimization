## Status: one lever left, and it is arithmetic
Round 19 (your base) is the fastest: total 2.523 ms, main-kernel `Duration` **2.5202 ms**, `dram__cycles_active` **97.35%** (best of all 19 rounds), `dram__bytes_read.sum` 2.2327 GB = the unique K+V footprint at 15.5 sectors/request, `dram__bytes_write.sum` 2.72 MB, 50 registers, 8256 B smem, grid 4096, total-minus-kernel gap 2.8 us. The read floor at ncu's sustained peak (911.2 GB/s) is 2.4503 ms, so 2.8% of DRAM cycles are still idle and the top stall is `long_scoreboard` (31.7 cycles/issue) - the kernel is short of *outstanding* reads per SM, not of work.
Current occupancy: shared memory allows **11** blocks/SM (102400/11 - 1024 = 8285 B available, we use 8256), but registers allow only 10 (65536/(128 x 50) = 10.24). One register short of the 11th block. That is 88 KB in flight per SM instead of 80 KB (+10%) with no other change.

## The change (one attribute, plus whatever it takes to fit 46 registers)
1. Annotate the main kernel with a per-instantiation launch bound so the 128-thread (GROUP_SIZE <= 8) version targets 11 blocks/SM, and the 256-thread (GROUP_SIZE 16) version targets 5 (65536/(256*5) = 51 registers, no spill risk there):
```
#define PA_MIN_BLOCKS(threads) (((threads) == 128) ? 11 : 5)
template <...> __global__ void __launch_bounds__(bdx * bdy * bdz, PA_MIN_BLOCKS(bdx * bdy * bdz))
paged_attention_kernel(const __grid_constant__ Params params) { ... }
```
(the template parameters are in scope on the attribute, as in `BatchDecodeKernelConfig`).
2. Then bring the register count to <= 46 for the 128-thread version *without spilling*. In order of preference, stopping as soon as `Local Memory Spilling Requests == 0` and `launch__registers_per_thread <= 46`:
   a. Let the launch bound do it and check: the compiler often finds 46 with no spill (the kernel is 10 state floats + 8 q floats + a few scalars).
   b. If it spills, shrink live ranges in the epilogue only: compute the partial-store address (`item`, `tmp_v`/`tmp_s` pointers) inside the `tz == 0` block after `sync_state`, and let `n_b`/`chunks_per_seq` be recomputed there from `seq_lens[batch_idx]` instead of being kept live across the whole loop (round 13's fixer already did this once).
   c. Do not restructure the loop, do not drop the L2 policies, do not change the block shape, `kPA_CHUNK_TOKENS`, the grid order (batch-fastest), or the merge kernel.

## Verify (report every number)
- `launch__registers_per_thread <= 46`, `Local Memory Spilling Requests == 0` and `Local Memory Spilling Request Overhead == 0` (a spill cancels the gain: 11 blocks/SM with local traffic is worse than 10 without).
- `launch__occupancy_limit_registers == 11`, `launch__occupancy_limit_shared_mem == 11`, `sm__warps_active.avg.pct_of_peak_sustained_active` (round 19: 63.44%), `launch__grid_size == 4096`.
- `dram__bytes_read.sum == 2.2327 GB`, `dram__cycles_active.avg.pct_of_peak_sustained_elapsed` must beat 97.35%, main-kernel `Duration` vs 2.5202 ms, harness total vs 2.523 ms.
- Run memcheck and the full correctness set (GROUP_SIZE 1/2/4/8/16 shapes, the 65536-token case, batch 1 / len 1).

## Revert rule (important, this is the last round)
If registers cannot be brought to 46 without spills, or the kernel does not beat 2.5202 ms, **restore round 19's file byte for byte** and report that you reverted. Round 19's kernel is the answer in that case; do not leave a slower variant behind and do not spend the round on any other idea (chunk size 2048 and 3-stage pipelines were both measured worse: 2.5337 and 2.5464 ms).

## Pitfalls
- The launch bound applies to the *template*, so the GROUP_SIZE 16 instantiation must get 5 blocks, not 11, or its registers are capped at 23 and it spills (it is not timed but it is a correctness case).
- Do not add `__launch_bounds__` to the merge kernel.
- Keep the uniform early return, the batch-fastest grid mapping and `item = (batch_idx*chunks_per_seq + chunk_idx)*num_kv_heads + kv_head_idx` exactly as round 19 has them.