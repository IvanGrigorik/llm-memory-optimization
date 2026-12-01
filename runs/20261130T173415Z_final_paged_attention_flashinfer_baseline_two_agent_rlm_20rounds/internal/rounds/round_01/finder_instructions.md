## Goal
Two measured losses in round 0 (2.547 ms, DRAM 96.96% of peak, dram__bytes_read.sum = 2.232 GB = exactly the unique K+V footprint):
(1) The host path does a D2H `cudaMemcpyAsync(seq_lens)` + `cudaStreamSynchronize` + a host-side plan + an H2D copy of the plan arrays on EVERY launch. The GPU sits idle for all of it (this is why the harness total is 2.547 ms while the kernel alone is 2.53 ms).
(2) The plan makes 142 chunks of ~238 pages but up to 306 pages (max/mean = 1.28), launched as exactly 1 wave (grid 1136 = 142*8). Achieved occupancy is 53.75% vs 66.67% theoretical, so the DRAM read stream goes idle at the end of the kernel (the last ~60 blocks drain alone; 60 blocks * ~16 GB/s is the saturation threshold).
Fix both: build the plan on the DEVICE (no sync, no host plan), and turn the main kernel into a persistent kernel that pulls fine-grained (sequence, chunk, kv-head) items from a device work queue. Nothing else about the math changes.

## Change 1: device-side plan kernel (new kernel, new name, e.g. `paged_attention_plan_kernel`)
Launch it `<<<1, 128, 0, stream>>>` immediately before the main kernel. Inputs: `seq_lens`, `batch`, `page_size`, `max_pages_per_seq`, `max_blocks` (= occupancy blocks/SM * num_sm), `items_target = 4`, plus an int32 scratch buffer and the work counter.
It writes into the int scratch buffer (all int32):
- `[0] n_items`, `[1] n_chunks`, `[2] C_pages`, `[3] pad`
- `chunk_start[n_chunks]`, `chunk_end[n_chunks]` (token indices inside the sequence) and `chunk_seq[n_chunks]`
- `o_indptr[batch+1]` = the exclusive prefix sum of `n_b` (chunks of sequence b)
- `*work_counter = 0` (must be zeroed here, every launch — no state may survive a launch)
Algorithm: `pages_b = ceil_div(seq_lens[b], 16)`; `total_pages = sum pages_b` (block reduction); `C = max(64, ceil_div(total_pages, items_target * max_blocks))`; `n_b = ceil_div(pages_b, C)`; `base_b = exclusive scan of n_b` (a serial scan by thread 0 over `batch` is fine, batch <= 64); `n_chunks = sum n_b`; `n_items = n_chunks * num_kv_heads`. For chunk j of sequence b: `sp = (j*pages_b)/n_b`, `ep = ((j+1)*pages_b)/n_b`, `chunk_start = sp*16`, `chunk_end = min(ep*16, seq_lens[b])`. Item index of that chunk for kv head h is `(base_b + j) * num_kv_heads + h` — keep this chunk-major / head-minor order, it keeps the 8 KV heads of the same page in flight at the same time (DRAM row-buffer locality).

## Change 2: host path (delete, do not keep a fallback)
Delete the D2H `cudaMemcpyAsync` + `cudaStreamSynchronize`, the host plan (`PartitionPagedKVCacheBinarySearchMinNumPagePerBatch`, `DecodeSplitKVIndptr`) and the int H2D copy. Per launch: compute `num_blocks_per_sm` with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (you may cache it in a function-local static; it does not depend on the inputs), `max_blocks = num_blocks_per_sm * num_sm`, `reserve` the workspace for the worst case `max_chunks_bound = items_target*max_blocks + batch`, `max_items_bound = max_chunks_bound * num_kv_heads` (the plan's `C` guarantees `n_chunks <= max_chunks_bound`), then launch plan kernel -> main kernel -> `VariableLengthMergeStates` (always, no split_kv branch).
- `tmp_v` layout is now `[item][local_head][head_dim]`, size `max_items_bound * bdy * HEAD_DIM` floats (compact, ~75 MB worst case; do NOT use the old `[chunk][num_qo_heads][head_dim]` layout).
- `tmp_s` stays `[item][num_qo_heads]` floats.
- The main kernel's partial store becomes `tmp_v + (item * bdy + ty) * HEAD_DIM + tx*vec_size` (was `o + (bx*num_qo_heads + qo_head_idx)*head_dim + ...`) and `tmp_s[item*num_qo_heads + qo_head_idx] = st.get_lse()`.
- In `PersistentVariableLengthMergeStatesKernel` add a runtime param `group` (= num_qo_heads/num_kv_heads) and read partials as `V + (((indptr[pos] + i) * group) + (head_idx % group)) * head_dim + tx*vec_size` (both the cp.async pred_load and the `num_index_sets == 1` fast path). `S[...]` stays `(indptr[pos]+i)*num_heads + head_idx`. Its `indptr` is now the device `o_indptr`.

## Change 3: persistent main kernel with work stealing
Grid becomes 1-D: `max_blocks` blocks, same block dim `(bdx, bdy, bdz)`. Keep the kernel name `paged_attention_kernel`. Add to `Params`: `const int32_t* chunk_seq/chunk_start/chunk_end; int32_t* o_indptr; int32_t* work_counter; uint32_t n_items; uint32_t num_kv_heads; uint32_t max_pages_per_seq;`. Body:
```
while (true) {
  __syncthreads();                       // previous item's shared reads done
  if (tx==0 && ty==0 && tz==0) s_item = atomicAdd(params.work_counter, 1);
  __syncthreads();
  int32_t item = s_item;                 // uniform across the block
  if (item >= (int32_t)params.n_items) break;
  uint32_t chunk = item / num_kv_heads, kv_head_idx = item % num_kv_heads;
  batch_idx = chunk_seq[chunk]; kv_head_idx = ...; qo_head_idx = kv_head_idx*bdy + ty;
  chunk_start = chunk_start[chunk]; chunk_end = chunk_end[chunk];
  stage_idx = 0; state_t<vec_size> st;   // fresh per item
  ... existing body unchanged (q_vec, page offsets, cp.async pipeline, qk/v loops, sync_state) ...
  ... partial store to tmp_v/tmp_s for this item ...
}
```
`partition_kv` is always true now, so `max_chunk_size = chunk_end - chunk_start`, `chunk_size = chunk_end - chunk_start`, `chunk_start` is the token offset. The last `cp_async::wait_group<0>(); block.sync();` already drains the pipeline before the next item.
Also: `paged_kv.indptr` no longer exists (the H2D copy is gone) — replace `paged_kv.indptr[batch_idx]` with `batch_idx * params.max_pages_per_seq` and `last_indptr` with `batch_size * max_pages_per_seq` (`IdType` int32; the product must be computed in 32-bit int, values are small).

## What to keep unchanged
The whole math: `compute_qk`, `update_local_state`, `sync_state`, `state_t`, the online softmax, the cp.async 2-stage pipeline and its `wait_group<2*num_stages_smem-1>()` calls, `NUM_STAGES_SMEM=2`, `tile_size_per_bdx`, `vec_size=8`, `bdx=16`, `bdy=GROUP_SIZE`, `bdz = num_threads/(bdx*bdy)`, the page-offset precompute, the merge kernel's merge math, and the `launch_paged_attention` signature.

## Pitfalls
- All threads must use the same item: the atomicAdd is done by one thread only, the result is broadcast through shared memory followed by `__syncthreads()`; the loop-exit test is uniform.
- Add a `__syncthreads()` at the top of the item loop before `kv_offset_smem` is rewritten (a block-wide sync must not be skipped by some warps).
- Registers: round 0 used 61/thread with 8 blocks/SM. If the loop pushes it above 64, occupancy drops to 7 blocks/SM. Check `launch__registers_per_thread` in the profile; if needed, `__launch_bounds__(num_threads)` with no min-blocks argument, or move cold values (chunk bounds) into shared memory.
- Do not early-return from the block for `item >= n_items` before a `__syncthreads()` that other warps still need.
- Verify in the profile: `dram__bytes_read.sum` must stay ~2.23 GB (not larger), DRAM throughput >= 96%, achieved occupancy above 60%, and the total must drop. If reads grew, the item order or the chunk bounds are wrong (overlapping chunks read tokens twice).