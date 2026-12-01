## Situation (measured; all five profiles agree)
Every round reads the same irreducible `dram__bytes_read.sum = 2.2327 GB` (the unique K+V footprint, 0% amplification, 15.45 sectors per warp request) and runs at 95.3-96.9% of ncu's sustained DRAM peak, `dram__cycles_active` 96.96% on *every* DRAM instance in round 0. The memory-side traffic that is not KV (partials `tmp_v`/`tmp_s` = 2.5 MB written + read, i.e. ~5 us) and the merge kernel are already negligible. So the whole remaining spread between rounds is block scheduling, and the reference point is round 0's kernel: **2.5323 ms with grid 1136 = 8 blocks/SM x 142 SMs, 61 registers, no `__launch_bounds__`**.
The two attempts since then each changed one thing and lost the other:
- round 5 clamped the grid to 1136 but added `__launch_bounds__(..., 8)`, which made the compiler use 64 registers -> kernel 2.5665 ms;
- round 6 dropped `__launch_bounds__` (56 regs) but also fused the merge with atomics/fences -> kernel 2.5772 ms.
The combination that has never been measured is the one both attempts were aiming at: round 4's two-launch design, grid pinned to exactly one wave, and NO `__launch_bounds__`. That is this round.

## The change (small, surgical: grid plumbing only)
Take round 4's file as-is (per-block warp plan `plan_pages`/`plan_count_chunks`/`plan_chunk_size`, balanced `sp = j*pages_b/n_b` split, separate merge kernel, 9232 B dynamic smem, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `NUM_STAGES_SMEM=2`, `tile_size_per_bdx`, cp.async pipeline, `compute_qk`, `update_local_state`, `sync_state`, partial stores). Change ONLY this:
```
int nb = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, Config::kernel(), Config::num_threads, Config::smem_size);
nb = constexpr_min(nb, 8);                          // one exact wave on this GPU
max_blocks   = (uint32_t)nb * (uint32_t)num_sm;     // 1136
max_chunks   = constexpr_max(max_blocks / num_kv_heads, 1U);   // 142 for kv_heads 8
grid = dim3(max_chunks, num_kv_heads);              // 1136 blocks
```
- Do NOT add `__launch_bounds__` anywhere on `paged_attention_kernel` (that is what cost round 5 its 13 us: it forced 64 registers). Leave the register count to the compiler; it was 55 in round 4 with the same body.
- Keep the occupancy query cached in a function-local static as round 4 does, so the timed path does no occupancy call.
- Keep the merge kernel and the two-launch path exactly as round 4 has them (its launch grid is `min(4096, max_seq_len*num_heads)` blocks, which is fine: the merge moves only ~5 MB).
- Do not re-add a plan kernel, an int scratch buffer, atomics, `__threadfence`, `cudaMemsetAsync`, or a persistent work-stealing loop.

## Sanity checks Fixer must run and report
1. `launch__grid_size == 1136`, `launch__registers_per_thread <= 64`, `Occupancy: Block Limit Registers >= 8`, `Local Memory Spilling Requests == 0`.
2. `n_chunks == 142` for the timed case, so every one of the 1136 blocks has work: with `C` chosen as the smallest page count whose balanced split fits `max_chunks`, 33853 total pages / 142 = 238 pages, and the search floor is 8 pages, so `C` lands at ~306 pages and `n_chunks = 142`. If `n_chunks < max_chunks` some blocks idle at the tail; if `n_chunks > max_chunks` the plan clamp is wrong. Add a debug-only `printf`-free check (e.g. compare the sum of per-block work) rather than leaving instrumentation in.
3. `dram__bytes_read.sum == 2.2327 GB` (unchanged: no overlapping chunks, no re-reads), `dram__cycles_active.avg.pct_of_peak_sustained_elapsed >= 96.5%`, and `paged_attention_kernel` `Duration <= 2.535 ms` (round 0's 2.5323 is the target; anything above 2.545 means the grid or the registers regressed).
4. Harness total: the goal is < 2.547 ms. If the kernel matches round 0 but the total does not, report the difference explicitly so the next round knows whether the merge launch is worth attacking.

## Pitfalls
- `nb` from the occupancy API may exceed 8 (round 4 got 9); the clamp is the whole point of this round, do not drop it.
- `max_chunks * num_kv_heads` must equal `max_blocks` for kv_heads 1, 2, 4 and 8 (1136, 568*... ) - check each: `max_blocks/num_kv_heads*num_kv_heads == max_blocks` holds for 1, 2, 4, 8 since 1136 = 16*71. For kv_heads that do not divide 1136, the last wave is partial, which is acceptable.
- Keep the uniform `if (bx >= n_chunks) return;` after the shared-scalar publish and its barrier (round 3's racecheck failure came from a global read-after-write, which round 4 already removed; do not reintroduce any global plan state).
- Do not touch the chunk split, the cp.async depth or the math: the kernel is at the DRAM roofline and any change there has cost time in every round so far.