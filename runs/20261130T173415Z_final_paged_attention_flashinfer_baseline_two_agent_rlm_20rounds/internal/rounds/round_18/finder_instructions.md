## Context (measured)
Round 16 (base, 2.534 ms total, main kernel 2.5269 ms, `dram__cycles_active` 97.09%, reads exactly the unique 2.2327 GB at 15.5 sectors/request) is at the DRAM wall; round 17 proved that finer chunks (2048) make it worse, so keep `kPA_CHUNK_TOKENS = 4096`. The only thing left in the hot loop that is pure overhead is the shared-memory page-offset rotation: `kv_offset_smem` (512 B) plus the `(iter + num_stages_smem) % bdx == 0` refresh branch that recomputes 128 offsets with a `fastdiv` every 16 iterations, and 72 M shared-load wavefronts per launch (87 K bank conflicts). It exists only to transpose the page-index computation across the 128 threads so each token's offset is computed once. That amortization buys nothing: lanes of a warp that compute the same offset are SIMD-redundant and cost no extra issue slots, and the `block_table` load they make is a single broadcast sector. So compute each thread's own offsets in registers and delete the shared table and the refresh branch.

## Change: page offsets in registers, no shared table, no refresh branch
In the base round's file, delete `kv_offset_smem`, its prologue fill, the in-loop refresh block (`if ((iter + num_stages_smem) % bdx == 0) { ... }`) and the `kv_offset[tile_size_per_bdx]` lookup. Replace with a small device helper used for both K and V:
```
// absolute token index inside the sequence for tile j of iteration it
// T = tile_size_per_bdx * bdy * bdz  (tokens per iteration)
// slot = (j * bdz + tz) * bdy + ty
__device__ __forceinline__ uint32_t page_off(const Params& params, uint32_t batch_idx,
                                             uint32_t kv_head_idx, uint32_t chunk_start,
                                             uint32_t chunk_size, uint32_t it, uint32_t slot,
                                             uint32_t tx, uint32_t last_indptr, uint32_t T) {
  const uint32_t abs_tok = it * T + slot;                 // token index inside the chunk
  const uint32_t page_iter = chunk_start / PA_PAGE_SIZE + (abs_tok / PA_PAGE_SIZE);
  uint32_t page = 0;
  if (page_iter < last_indptr) page = max((uint32_t)__ldg(params.paged_kv.indices + page_iter), 0U);
  return page * params.paged_kv.stride_page + kv_head_idx * params.paged_kv.stride_h +
         (abs_tok & (PA_PAGE_SIZE - 1)) * params.paged_kv.stride_n + tx * vec_size;
}
```
- `abs_tok / PA_PAGE_SIZE` is `abs_tok >> 4` and `abs_tok & 15` (page size is 16 and `chunk_start` is a multiple of 16, so no offset is needed); keep `chunk_start` page-aligned (it is: `chunk_idx * kPA_CHUNK_TOKENS`).
- Use the value where the code currently does `paged_kv.k_data + kv_offset[j]`: `paged_kv.k_data + (size_t)page_off(..., iter + num_stages_smem, slot_j, ...)`. Keep the existing predicate `token < chunk_size` (`((iter + num_stages_smem) * T + slot_j) < chunk_size`) unchanged, and keep `SharedMemFillMode::kNoFill` for K and `kFillZero` for V, the `L2::evict_first` policy, the uint32 offsets and the `(size_t)` cast at the pointer add.
- Prologue: compute the offsets for iterations `0 .. num_stages_smem-1` the same way (they are the same expression with `it = 0..num_stages-1`), so nothing needs a barrier before the first `cp_async::commit_group()`.
- To keep the `block_table` load off the critical path, prefetch it one iteration ahead: keep a 2-entry register array per tile j (`page_id[2]`, alternating), loaded for iteration `it + num_stages_smem + 1` at the top of the body and consumed in the next iteration. Registers: at most `2 * tile_size_per_bdx` extra (tile is 1 for GROUP_SIZE > 1).
- `last_indptr = batch_size * max_pages_per_seq` as today (int32).

## Result expected
- Dynamic smem: 8704 -> 8192 B (`Config::smem_size` loses the offset-table term). Registers must stay <= 51 (10 blocks/SM). **Do not add `__launch_bounds__`**; if registers exceed 51 the occupancy drops to 9 and the round loses, so if the prefetch array pushes them over, drop the prefetch (compute inline) and re-check.
- 72 M shared-load wavefronts and 87 K bank conflicts should disappear from the profile; instruction count should drop by ~5-8%.

## Verify and report
`launch__registers_per_thread <= 51`, `launch__shared_mem_per_block_dynamic == 8192`, `launch__grid_size == 2048`, `dram__bytes_read.sum == 2.2327 GB` (growth means wrong offsets), `dram__cycles_active.avg.pct_of_peak_sustained_elapsed` vs 97.09%, main-kernel `Duration` vs 2.5269 ms, harness total vs 2.534 ms. Run memcheck and the correctness cases (especially the 65536-token case, whose chunk crosses 4096 pages, and the batch-1/len-1 case).
If the kernel is slower, revert to the base round's file unchanged and say so - the base round stays the answer.

## Pitfalls
- `page_iter` must be compared against `last_indptr` (the sequence's page bound) exactly as `protective_get_kv_offset` did, and `max(..., 0)` must clamp the driver's -1 entries; otherwise a load can go out of bounds.
- `stride_page`, `stride_h`, `stride_n` are in halves (elements), not bytes.
- `slot_j = (j * bdz + tz) * bdy + ty` must match the token the *consumer* reads: `compute_qk`/`update_local_state` read `smem + (j * bdx + tx) * vec_size` for the same j, so the K/V destination layout is unchanged; only the global source offset changes.
- Do not touch the math, the block shape, `kPA_CHUNK_TOKENS`, the merge kernel, or the L2 policies.