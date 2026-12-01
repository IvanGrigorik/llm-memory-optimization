## Read this first: the kernel is at the DRAM roofline, the geometry is not
Every round reads the same irreducible `dram__bytes_read.sum = 2.2327 GB` (the exact unique K+V footprint; sectors/request 15.45, bytes/sector 100%) at 95.99-96.77% of sustained DRAM peak, and the kernel-to-kernel spread over ten profiles is 0.8% with the harness's own repeat spread at 0.8% (round 0's totals ranged 2.5459-2.5671). So there is no algorithmic headroom left: the only thing that still separates rounds is *occupancy geometry*, and round 0's kernel (2.5323 ms, still the fastest) has the one geometry nobody has combined with a cheap prologue: **2 cp.async stages at 8-10 blocks/SM with ~1 wave of blocks that all have work**.
Round 13 (your base) is the best design we have for the prologue and the epilogue: plan-free 3-D grid, overhead down to 6.2 us (round 10: 15.4 us), but it kept 3 stages / 7 blocks/SM (13312 B smem) and measured a 2.5528 ms kernel. This round keeps its prologue and merge byte-identical and changes only the occupancy geometry to round 0's.

## Change 1: 2 stages + uint32 page offsets -> 9-10 blocks/SM
- `NUM_STAGES_SMEM = 3` -> `2`. Everything is parametric: both waits become `cp_async::wait_group<3>()` (they are written `2 * num_stages_smem - 1`), the prologue issues 2 K groups + 2 V groups, `static_assert(num_stages_smem <= bdx)` still holds, and the page-offset circular buffer (`(iter + num_stages_smem) % bdx == 0` refresh) still covers the 2-stage prefetch.
- `kv_offset_smem` and the register `kv_offset[tile_size_per_bdx]` -> `uint32_t` (all KV offsets are < 4.29e9; the cache is 2.5 GB). Cast at the pointer add: `paged_kv.k_data + (size_t)kv_offset[j]`, and `protective_get_kv_offset` may keep returning `size_t` (truncate on store). Update `smem_md_bytes` / `Config::smem_size` to `sizeof(uint32_t)`: the dynamic smem becomes `9216 + 512 = 9728 B`, so with the 1 KB driver reserve the occupancy is **10 blocks/SM (9 if the compiler lands at 56 registers) = 1420 (or 1278) resident blocks**.

## Change 2: keep the plan-free grid, and make it one exact wave
Keep round 13's prologue exactly: `kPA_CHUNK_TOKENS = 4096`, `chunks_per_seq = max(1, ceil_div(max_pages_per_seq, 256))`, launch `dim3(chunks_per_seq, num_kv_heads, batch)`, `batch_idx = blockIdx.z`, `kv_head_idx = blockIdx.y`, `chunk_start = blockIdx.x * 4096`, `if (chunk_start >= len_b) return;`, `chunk_size = min(4096, len_b - chunk_start)`, `item = (batch_idx * chunks_per_seq + blockIdx.x) * num_kv_heads + kv_head_idx`. Do NOT reintroduce any plan, shared publish, occupancy query or `max_chunks` param.
With 4096-token chunks the timed case has 162 useful chunks per kv head = **1296 blocks, i.e. exactly one resident wave at 9 blocks/SM** (1278) - that is the property round 0 had and round 13 lost (2048 launched blocks over 2 waves at 7/SM).

## Keep
The lean register-only merge kernel from round 13 (`__ldcg`, one warp per query head, lane = 4 dims, V by GROUP-LOCAL head, S by GLOBAL head, plan-free `n_b = ceil_div(len, 4096)` and `item0 = pos * chunks_per_seq * num_kv + kv`, `n_b == 0` zeros / `n_b == 1` copy), the `n_b == 1` direct-`out` fast path in the main kernel, two launches per call, no `__launch_bounds__`, no fences/atomics/memset, `cudaFuncSetAttribute` before anything else, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, `PrefetchMode::kPrefetch`, `compute_qk`, `update_local_state`, `sync_state`, `launch_paged_attention`'s signature and the literal kernel name.

## Verify and report
`launch__grid_size == 2048`, `launch__blocks_per_sm` (9 or 10), `launch__registers_per_thread <= 56`, `Local Memory Spilling Requests == 0`, `dram__bytes_read.sum == 2.2327 GB` (growth means the chunk tiling broke), `dram__cycles_active.avg.pct_of_peak_sustained_elapsed >= 96.6%` (round 13: 96.23; round 0: 96.96), main-kernel `Duration` vs round 13's 2.5528, round 10's 2.5416 and round 0's 2.5323 ms, and the harness total vs 2.557 ms.
If the register count exceeds 56 or the kernel is slower than 2.5528, report the numbers and revert to 3 stages rather than trying anything else.

## Pitfalls
- Do not touch the math, the block shape, the merge indexing or the chunk size; every round that changed two things at once (5, 9, 11) lost more than it gained.
- Keep the uniform early return before any barrier or shared write.
- Keep the `(size_t)` cast on the KV pointer add - `uint32_t` offsets silently wrap otherwise.
- GROUP_SIZE 1/2/4/16 correctness cases exist: the merge must mask warps with `h >= GROUP_SIZE` and the `n_b == 0/1` paths must stay.