## Status
Round 16 (your base) is the fastest so far: total 2.534 ms, main-kernel `Duration` 2.5269 ms, `dram__cycles_active` **97.09%** (best of all rounds), `dram__bytes_read.sum` 2.2327 GB, `dram__bytes_write.sum` down to 2.68 MB (the evict_last partials now stay in L2). The ncu-sustained-peak floor for the 2.2327 GB read is 2.4503 ms, so the remaining 77 us is almost exactly the DRAM idle time (2.91% of cycles). The kernel is not short of in-flight bytes (10 blocks/SM x 2 stages x 4 KB = 80 KB per SM); what makes DRAM idle is the *tail*: with `kPA_CHUNK_TOKENS = 4096` the timed case launches 2048 blocks of which 1296 are useful, they all fit in the 1420 resident slots (0.91 waves), and the per-SM token load is very uneven - I computed the static distribution from the length distribution: max/mean = **1.34**, min/mean = 0.58. The SMs holding the big sequences keep streaming long after the others have finished, and during that drain DRAM is under-fed.

## The change (one constant, everything else byte-identical)
`kPA_CHUNK_TOKENS = 4096` -> **`2048`** (128 pages). Nothing else changes: keep round 16's 2 cp.async stages, the uint32 page offsets, the `L2::evict_first` policy on the KV `cp.async` loads, the `L2::evict_last` policy on the partial stores, the plan-free grid `dim3(chunks_per_seq, num_kv_heads, batch)`, the uniform early return, the `n_b == 1` direct-`out` path, the block shape, the math, and the register-only merge kernel.

Consequences you must let flow from the constant (do not hard-code any of them):
- `chunks_per_seq = max(1, ceil_div(max_pages_per_seq, 2048 / PA_PAGE_SIZE))` = `ceil_div(max_pages_per_seq, 128)` -> 8 for the timed case, so the grid is `dim3(8, 8, 64)` = 4096 blocks (2384 useful, 1.68 waves at 10 blocks/SM); for the 65536-token case `max_pages_per_seq` 4096 -> 32, grid (32,2,1).
- The partial workspaces must be sized from the same bound: `batch * chunks_per_seq * num_kv_heads` items (4096 for the timed case) -> `tmp_v` 16.8 MB, `tmp_s` 0.5 MB. Recompute the reserve from the new bound; do not keep the old sizes.
- The merge kernel's `n_b = ceil_div(seq_lens[pos], kPA_CHUNK_TOKENS)` follows the constant, so it automatically merges 2x more partials per (sequence, kv head); its `item0`/stride formulas are unchanged.

Expected effect: the per-SM token load becomes max/mean **1.14** (from 1.34), the tail granularity halves (2048 tokens instead of 4096), and because the partials are `evict_last` in a 96 MB L2 the extra 5 MB of partials should not reach DRAM. The cost is 2x the block prologues (q load + offset table) and 2x the block-table reads - both small.

## Verify and report (this is the decision data)
- `launch__grid_size == 4096`, `launch__registers_per_thread <= 56`, `Local Memory Spilling Requests == 0`, `dram__bytes_read.sum` (report it; a rise above 2.24 GB means the extra partials or block-table reads are reaching DRAM and the change is not worth it), `dram__bytes_write.sum`, `dram__cycles_active.avg.pct_of_peak_sustained_elapsed` (**must rise above 97.09%** if the tail was the cause), main-kernel `Duration` vs round 16's 2.5269 ms, and the harness total vs 2.534 ms.
- If DRAM active falls or the kernel gets slower, report both numbers and revert to `kPA_CHUNK_TOKENS = 4096` in the same round (that is a legal single retry): the 4096 version is the one to keep if 2048 does not win.

## Pitfalls
- Do not change the chunk constant in only one place: the host bound, the kernel, and the merge must all use `kPA_CHUNK_TOKENS`.
- Keep the early return `if (chunk_start >= len_b) return;` uniform and before any barrier.
- Keep both L2 policies exactly as round 16 has them (in-block `createpolicy`, `.L2::cache_hint`); do not move them into a live register.
- Keep `__ldcg` in the merge and keep V indexed by the group-local head `w`, S by the global head `h`.
- Do not touch the pipeline depth, the block shape, or the merge mapping in this round: this is a one-constant experiment, so the result is interpretable.