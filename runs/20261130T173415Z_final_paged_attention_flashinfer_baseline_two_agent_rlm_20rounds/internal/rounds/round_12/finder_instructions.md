## The measurement to act on
Round 10 is our best total (2.557 ms, main kernel 2.5416 ms). Round 0's kernel is still the fastest kernel (2.5323 ms) and the two differ in exactly one geometric property, not in the math: round 0's blocks are *smaller and more numerous* — 142 chunks of ~3810 tokens, max/mean per-SM load 1.285 — while round 10 has 124 chunks of ~4364 tokens with max/mean **1.541** (I recomputed both from the plan formula and the length distribution: 33853 pages over 64 sequences, C = 367 pages vs C = 306 pages). A block that must read 1.5x the average number of bytes finishes after the DRAM stream has already drained, which is exactly the 0.5% (13 us) that separates round 10's kernel from round 0's. Round 11 tried to fix this but bundled it with the per-warp plan, which raised registers from 48 to 64 (that alone costs blocks/SM) and added 28 M instructions — so the geometry was never tested cleanly.
This round keeps round 10's plan code and lean merge EXACTLY and only changes the geometry to round 0's: 2 cp.async stages, 9 blocks/SM, 159 chunks, all blocks resident.

## Change 1: uint32 page offsets (this is what buys the 9th block/SM)
In round 10's file, `kv_offset_smem` is `size_t*` (8 B per entry) and the `kv_offset[tile_size_per_bdx]` register array is `size_t`. All offsets are < 4.29e9 (the KV cache is 2.5 GB), so make both `uint32_t`:
- `uint32_t* kv_offset_smem = (uint32_t*)(smem + smem_kv_region);` and `uint32_t kv_offset[tile_size_per_bdx];`
- when adding to the pointer, cast explicitly: `paged_kv.k_data + (size_t)kv_offset[j]`.
- `protective_get_kv_offset` may keep returning `size_t`; store `(uint32_t)` of it.
- `smem_extra` becomes `constexpr_max(tile_size_per_bdx * num_threads * sizeof(uint32_t), 2 * bdy * bdz * sizeof(float))`, so the dynamic smem drops to `9216 + 512 + 20 = 9748 B` for the timed case, and with the 1 KB driver reserve that is **9 blocks/SM** (10772 x 9 < 102400).

## Change 2: back to 2 cp.async stages
`NUM_STAGES_SMEM = 3` -> `2`. Everything dependent is parametric (`wait_group<2 * num_stages_smem - 1>` becomes `wait_group<3>`, the prologue issues 2 K groups + 2 V groups, `static_assert(num_stages_smem <= bdx)` still holds). Result: `max_blocks = 9 * 142 = 1278`, `max_chunks = 159`, grid `dim3(159, 8)` = **1272 blocks, all resident at 9 per SM** (1.0 wave), 18 in-flight stage slots per SM, and the plan's binary search now yields `C = 263` pages, so the per-SM load ratio drops from 1.541 to about 1.24 — round 0's balance.

## Change 3 (report only, do not "fix"): keep the plan style of round 10
Keep the warp-0 plan + 5-int shared publish + one `__syncthreads()` + uniform early return that round 10 uses. Do NOT move the plan into every warp (round 11 did that: registers 48 -> 64 and +28 M instructions, and it lost 1%). Do not hoist plan scalars into the hot loop; read them from the shared slot where round 10 reads them (including the `s_chunk[4] == 1` single-chunk direct-`out` path).

## Keep unchanged
Round 10's main body: `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, `PrefetchMode::kPrefetch`, `compute_qk`, `update_local_state`, `sync_state`, the partial stores, the `n_b == 1` fast path that writes `out` directly, and the lean register-only merge kernel (`__ldcg`, one warp per query head, lane = 4 dims, V by GROUP-LOCAL head, S by GLOBAL head, `n_b == 0` zeros, `n_b == 1` no-op, `plan_base_chunk` mapping item = `(base_b + c)*num_kv_heads + kv`). Two launches per call, cached occupancy, no `__launch_bounds__`, `cudaFuncSetAttribute` before the occupancy query, no fences/atomics/memset.

## Verify and report
- `launch__grid_size == 1272`, `launch__blocks_per_sm == 9`, `Occupancy: Block Limit Shared Mem == 9`, `launch__registers_per_thread <= 56` (round 10 was 48; if the uint32 change pushes it above 56, stop and report), `Local Memory Spilling Requests == 0`.
- `dram__bytes_read.sum == 2.2327 GB` (growth = the plan diverged between the two kernels or chunks overlap), `dram__cycles_active.avg.pct_of_peak_sustained_elapsed >= 96.6%`, main-kernel `Duration <= 2.5416 ms` (round 10) with 2.5323 ms as the target, and the harness total vs 2.557 ms.
- Run memcheck and racecheck before submitting.

## Pitfalls
- Do not change the merge kernel's `C` computation: it must call the same `plan_chunk_size` with the same `max_chunks` (= 159 now) and the same balanced `sp = j*pages_b/n_b` split, or the item indexing breaks (rounds 6 and 10 both failed exactly there).
- `max_chunks` must come from the same cached `max_blocks` the main kernel uses; both kernels must agree on 159.
- Keep the uniform `if (bx >= n_chunks) return;` after the publish barrier.
- If registers exceed 56 or the kernel gets slower, revert only Change 1+2 (back to 3 stages) and report both numbers; do not touch the math, the block shape, or the merge.