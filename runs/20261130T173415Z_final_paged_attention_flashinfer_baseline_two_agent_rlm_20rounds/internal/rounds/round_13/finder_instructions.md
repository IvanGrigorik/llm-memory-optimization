## Why this change
Round 10 is our best total (2.557 ms, main kernel 2.5416 ms). The one thing our kernel does that round 0's kernel (2.5323 ms, still the fastest) does NOT do is compute the decode plan inside every block: `plan_chunk_size` runs a 9-step binary search over all 64 sequences, each step a 64-iteration loop with `__ldg(seq_lens+b)` and a 5-shuffle warp reduction, followed by a 5-int shared publish and a `__syncthreads()` before the block can issue its first `cp.async`. Round 3 measured that cost: same body, same grid, same 61 registers as round 0, only the plan moved into the blocks -> 2.5622 vs 2.5323 ms (1.2%). Every round since has carried it. This round deletes the plan completely: the block derives its own (sequence, chunk, kv head) from `blockIdx`, so the kernel prologue is a handful of instructions, exactly like round 0's `request_indices` read.

## Change 1: 3-D grid, chunk index from blockIdx, no plan at all
Host: `constexpr uint32_t kChunkTokens = 4096;` (256 pages), `chunks_per_seq = max(1u, ceil_div(max_pages_per_seq, kChunkTokens / PA_PAGE_SIZE))` (4 for the timed case: max_pages_per_seq 1024), and launch
```
kernel<<<dim3(chunks_per_seq, num_kv_heads, batch_size), dim3(bdx,bdy,bdz), smem_size, stream>>>(params);
```
In the kernel (replace the whole plan block, the shared publish and the `if (bx >= n_chunks) return;`):
```
const uint32_t chunk_idx = blockIdx.x, kv_head_idx = blockIdx.y, batch_idx = blockIdx.z;
const uint32_t len_b = (uint32_t)params.paged_kv.kv_len[batch_idx];        // seq_lens
const uint32_t chunk_start = chunk_idx * kChunkTokens;
if (chunk_start >= len_b) return;                    // uniform, block-wide, no barrier involved
const uint32_t chunk_size = min(kChunkTokens, len_b - chunk_start);
const uint32_t n_b = ceil_div(len_b, kChunkTokens);  // chunks of this sequence (for the partial/out path)
const uint32_t item = (batch_idx * chunks_per_seq + chunk_idx) * num_kv_heads + kv_head_idx;
```
Delete `plan_pages`, `plan_count_chunks`, `plan_chunk_size`, `plan_base_chunk`, `params.max_chunks`, the shared 5-int slot and its barrier, and the `packed_page_iter_base` use of the old chunk index (it becomes `batch_idx * max_pages_per_seq * page_size + chunk_start`, all int32). Grid.x = 4 means ~37% of the blocks (`chunk_start >= len_b`) exit in a few cycles with no memory traffic: that is cheaper than a binary search in every block, and it keeps the block size in tokens at 4096 max / 3340 mean (ratio 1.23, better than round 0's 1.285).

## Change 2: partials indexed by (batch, chunk, kv head), merge with no plan
`item` above is the partial index; workspace bound = `batch_size * chunks_per_seq * num_kv_heads` items (`tmp_v[item*GROUP_SIZE*HEAD_DIM]`, `tmp_s[item*num_qo_heads]`; 2048 items = 8.4 MB + 0.26 MB for the timed case). Keep round 10's lean register-only merge kernel (`__ldcg`, one warp per query head, lane = 4 dims, V by GROUP-LOCAL head, S by GLOBAL head, no smem/barrier/cp.async) but drop its plan: grid = `batch_size * num_kv_heads` blocks, `pos = blockIdx.x / num_kv_heads`, `kv = blockIdx.x % num_kv_heads`, `n_b = ceil_div(len_b, kChunkTokens)`, `item0 = (pos * chunks_per_seq) * num_kv_heads + kv`, stride between consecutive chunks `num_kv_heads`. Keep the `n_b == 0` (zeros) and `n_b == 1` (copy) fast paths.

## Keep everything else from round 10 byte-identical
`NUM_STAGES_SMEM = 3` (both `wait_group<2*num_stages_smem-1>` = 5), `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, `PrefetchMode::kPrefetch`, the page-offset prologue and its `(iter + num_stages_smem) % bdx == 0` refresh, `compute_qk`, `update_local_state`, `sync_state`, the partial stores, and the `n_b == 1` fast path that skips the partial round trip and writes `out` directly (use the new `n_b`). Cached occupancy, `cudaFuncSetAttribute` before the occupancy query, no `__launch_bounds__`, two launches per call, no fences/atomics/memset. `launch_paged_attention`'s signature and the literal kernel name stay.

## Verify and report
`launch__grid_size == 2048` (4 x 8 x 64), `launch__registers_per_thread <= 56`, no spill, `dram__bytes_read.sum == 2.2327 GB` (must not grow: the chunks tile each sequence exactly once), `dram__cycles_active.avg.pct_of_peak_sustained_elapsed >= 96.4%`, main-kernel `Duration` vs round 10's 2.5416 ms and round 0's 2.5323 ms, and the harness total vs 2.557 ms.

## Pitfalls
- `blockIdx.z` is the batch index now: the early return must be uniform for the block (it is: it depends only on blockIdx and seq_lens).
- Do not read `seq_lens` through the plan helpers; a single `params.paged_kv.kv_len[batch_idx]` load per block is enough (all threads load the same address).
- Keep the int32 arithmetic for `packed_page_iter_base` (`batch_idx * max_pages_per_seq * page_size + chunk_start`, max ~16.7 M) and the `size_t` cast at the pointer add.
- Correctness cases: `max_pages_per_seq` 4096 with one 65536-token sequence gives `chunks_per_seq = 16`, grid (16,2,1) = 32 blocks - fine, and the merge's `n_b` must be 16 there; batch 1/len 1 gives `chunks_per_seq = 1` and the `n_b == 1` direct-`out` path; MQA (GROUP_SIZE 16) must still work with `bdy = 16`.
- Do not change the block shape, the pipeline depth or the math: only the plan and the grid.