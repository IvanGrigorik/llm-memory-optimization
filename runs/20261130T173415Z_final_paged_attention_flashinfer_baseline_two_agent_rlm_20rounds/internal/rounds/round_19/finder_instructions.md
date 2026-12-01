## Where we stand (measured, all rounds)
Round 18 (your base) is the fastest: total 2.531 ms, main-kernel `Duration` 2.5293 ms, `dram__cycles_active` 97.0%, `dram__bytes_read.sum` 2.2327 GB = the unique K+V footprint at 15.5 sectors/request, `dram__bytes_write.sum` 2.68 MB, registers 50, smem 8256 B, 10 blocks/SM. 2.2327 GB at ncu's sustained peak (911.2 GB/s) is 2.4503 ms, so the kernel is 3.2% above an ideal that ignores DRAM refresh; 97% active is essentially the refresh ceiling. The only idle left is the drain: 1296 useful blocks land in 1420 resident slots, and the *static* per-SM token load is uneven because the launch order determines the SM assignment. I modelled both possible launch orders over five seeds (round-robin block->SM):

| launch order | per-SM load max/mean (seeds 0,1,7,17,19) |
|---|---|
| current: `(chunk, kv, batch)` with chunk fastest | 1.344, 1.301, 1.326, 1.319, 1.336 |
| proposed: `(batch, kv, chunk)` with batch fastest | 1.237, 1.267, 1.312, 1.273, 1.297 |

The proposed order is better in every seed (average ratio 1.325 -> 1.277), because a sequence's chunks then land 512 blocks apart in the launch order and spread across widely separated SMs instead of 8 neighbouring ones. This is the last free lever; it costs nothing and changes no memory access pattern inside a block.

## Change (grid dimension order only)
Base round 18's file, byte-identical except the grid mapping:
- Host: `kernel<<<dim3(batch_size, num_kv_heads, chunks_per_seq), dim3(bdx, bdy, bdz), Config::smem_size, stream>>>(params)` (same total block count: 64 x 8 x 8 = 4096 for the timed case).
- Kernel: `const uint32_t batch_idx = blockIdx.x; const uint32_t kv_head_idx = blockIdx.y; const uint32_t chunk_idx = blockIdx.z;` and everything else derived exactly as now: `chunk_start = chunk_idx * kPA_CHUNK_TOKENS`, the uniform early return `if (chunk_start >= len_b) return;` (still before any barrier or shared write), `chunk_size = min(kPA_CHUNK_TOKENS, len_b - chunk_start)`, and the partial index `item = (batch_idx * chunks_per_seq + chunk_idx) * num_kv_heads + kv_head_idx` (formula unchanged - only where the three indices come from changes).
- Keep `len_b` loaded once per block from `params.paged_kv.kv_len[batch_idx]` and note that with `blockIdx.x` as the batch, all threads of the block still read the same address.

Everything else stays byte-identical: 2 cp.async stages, the register page offsets (`pa_kv_offset`, no shared offset table), `L2::evict_first` on the KV cp.async loads, `L2::evict_last` on the partial stores, `kPA_CHUNK_TOKENS = 4096`, the `n_b == 1` direct-`out` path, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, `compute_qk`, `update_local_state`, `sync_state`, the register-only merge kernel (`__ldcg`, one warp per (batch, kv, head), V by group-local head, S by global head), two launches, no `__launch_bounds__`, no atomics/fences/memset, `launch_paged_attention`'s signature and the literal kernel name.

## Verify and report
`launch__grid_size == 4096`, `launch__registers_per_thread <= 51`, `launch__shared_mem_per_block_dynamic == 8256`, `Local Memory Spilling Requests == 0`, `dram__bytes_read.sum == 2.2327 GB`, `dram__cycles_active.avg.pct_of_peak_sustained_elapsed` (must beat 97.0%), main-kernel `Duration` vs 2.5293 ms, harness total vs 2.531 ms. Run memcheck plus the correctness cases (batch 1, batch 3/4 heads, MQA with 1 kv head, the 65536-token case with `chunks_per_seq = 32`, and the len-1 case where `n_b == 1`).

## Pitfalls
- `blockIdx.z` is now the chunk index, so `chunks_per_seq` must be the same value the host used for `dim3(..., ..., chunks_per_seq)`; pass it in `Params` (or reuse the existing field) - do not recompute it in the kernel from anything else.
- Do not swap the dimensions in one place only: the host launch, the three index reads and the partial index must all agree, or the merge reads wrong partials (this exact mistake cost rounds 6 and 10 a submission).
- Keep the early return uniform: it depends only on `blockIdx.z` and `seq_lens`, so it is.
- If the kernel does not beat 2.5293 ms, revert to round 18's file unchanged and say so: round 18 is then the final answer, and I need its numbers intact.