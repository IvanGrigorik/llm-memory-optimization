## The measurement that decides this round
All five rounds read the same, irreducible 2.2327 GB (unique K+V footprint, 0% amplification) and all sit at 95.6-96.8% of ncu's DRAM peak, so the differences between rounds are pure scheduling, not algorithm. Kernel-only durations (`Duration` of `paged_attention_kernel`):

| round | grid | regs | DRAM active % | kernel ms |
|---|---|---|---|---|
| 0 | 1136 | 61 | 96.96 | **2.5323** |
| 3 | 1136 | 61 | 95.84 | 2.5622 |
| 4 | 1272 | 55 | 96.47 | 2.5456 |

Round 0 is fastest because its grid is EXACTLY one full wave: 1136 blocks = 8 blocks/SM x 142 SMs, every SM holding exactly 8 blocks, and `dram__cycles_active` 96.96% on every DRAM instance. Round 4 kept round 0's body but its cached occupancy query returned 9 blocks/SM, so it launched 1272 blocks: 136 SMs get 9 blocks and 6 SMs get 8, i.e. the DRAM stream is fed unevenly and the kernel lost 13 us (0.5%) for nothing. Round 4 is otherwise the right base: two launches per call, no plan kernel, no int scratch, same body as round 0.

## Change (one small, targeted edit; do not touch the kernel body)
In the host path of the base round, pin the wave:
```
int nb_per_sm = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_per_sm, Config::kernel(), Config::num_threads, Config::smem_size);
nb_per_sm = min(nb_per_sm, 8);                       // 8 blocks/SM == one exact wave
max_blocks = (uint32_t)nb_per_sm * (uint32_t)num_sm; // 1136 on this GPU
max_chunks = max(1u, max_blocks / num_kv_heads);     // 142 for kv_heads 8, 284 for 4, 1136 for 1
```
and annotate the kernel `__launch_bounds__(128, 8)` (i.e. `__launch_bounds__(Config::num_threads, 8)` is not needed; write the literal `__launch_bounds__(128, 8)` on `paged_attention_kernel` since `num_threads` is 128 for every GROUP_SIZE <= 8) so the compiler cannot raise the register count above 64 and the 8-blocks/SM guarantee matches the grid. Grid stays `dim3(max_chunks, num_kv_heads)`, which is then exactly `1136 = 8 x 142` blocks for the timed case and exactly `8 x 142` for kv_heads 1, 2 and 4 too (`max_chunks * num_kv_heads == max_blocks` in all of them).

Keep everything else identical to the base round: the warp-synchronous plan helpers (`plan_pages` / `plan_count_chunks` / `plan_chunk_size`), the 4-scalar shared publish + uniform `if (bx >= n_chunks) return;`, the balanced `sp = j*pages_b/n_b`, `ep = (j+1)*pages_b/n_b` chunk split, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `NUM_STAGES_SMEM=2`, `tile_size_per_bdx`, 9.2 KB dynamic smem, the cp.async pipeline with `PrefetchMode::kPrefetch`, `compute_qk`, `update_local_state`, `sync_state`, the partial stores to `tmp_v`/`tmp_s`, the merge kernel with its `head_idx / group` addressing, and `launch_paged_attention`'s signature plus the literal kernel name.

## Pitfalls
- Do not let `max_chunks * num_kv_heads` exceed `max_blocks`: with the plan floor `C = 8` pages and 33853 total pages the search lands on `C = 306`, `n_chunks = 142`, so all blocks have work; for the correctness cases (`kv_heads` 1/2/4, batch 1..8) some blocks exit at `bx >= n_chunks`, which is fine and must stay a uniform early return placed after the shared publish and its barrier.
- `__launch_bounds__(128, 8)` must not push registers so low that the compiler spills: check `Local Memory Spilling Requests == 0` and `launch__registers_per_thread` (round 4 used 55, round 0 used 61; anything in 48..64 is fine).
- Do not change the merge kernel's launch (it is unchanged from the base round).
- Do not re-add a plan kernel, an int workspace, or a work-stealing loop.

## Verify in the profile
`launch__grid_size == 1136`, `launch__registers_per_thread <= 64`, `Occupancy: Block Limit Registers >= 8`, `dram__bytes_read.sum == 2.2327 GB` (unchanged: no chunk overlap), `dram__cycles_active.avg.pct_of_peak_sustained_elapsed >= 96.5%`, `paged_attention_kernel` `Duration <= 2.532 ms`, and the harness total below round 0's 2.547 ms. If the grid comes out as anything other than 1136 for the timed case, the clamp is not applied.