## Where the last measurable time is (from the profiles)
Round 14 (your base) has main-kernel `Duration` 2.5336 ms, `dram__cycles_active` 96.91%, and `dram__bytes_read.sum = 2.2327 GB`. That 2.2327 GB is not only KV: the unique K+V footprint is 2.2281 GB, so ~4.6 MB of it is the merge kernel reading back the `tmp_v`/`tmp_s` partials that the main kernel just wrote (`dram__bytes_write.sum = 4.54 MB`). The measured `lts__t_sector_hit_rate.pct` is **0.21%**: the 2.2 GB KV stream has zero reuse yet it is cached with default (evict-normal) priority, so it flushes the partials out of the 96 MB L2 before the merge can read them. That round trip costs ~9 MB of DRAM traffic across two kernels, i.e. ~5-10 us, which is exactly the gap between our total (2.542 ms) and the kernel (2.5336 ms).

## The change: tell L2 that the KV stream is streaming and the partials are hot
Base: round 14, unchanged in every other respect. Two PTX-level edits only.

1) KV loads (`cp_async::pred_load_128b`, used for both K and V): add an L2 cache policy so the streamed KV lines are evicted first.
```
uint64_t policy;                                   // once per thread, before the loop
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
...
// in the 4 variants of pred_load_128b, replace
//   "cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;"
// with
//   "cp.async.cg.shared.global.L2::128B.L2::cache_hint [%0], [%1], %2, %3, %4;"
asm volatile("cp.async.cg.shared.global.L2::128B.L2::cache_hint [%0], [%1], %2, %3, %4;\n"
             :: "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16), "r"(src_in_bytes), "l"(policy));
```
Keep the `L2::128B` prefetch and the `src_in_bytes` (0/16) zero-fill behaviour exactly as they are; the predicate variant keeps its `@p` guard. Pass the policy as an extra argument to `pred_load_128b` / `pred_load` (default it so the merge kernel's call sites still compile, or give the merge its own plain path).

2) Partial stores and the merge's reads stay as they are, but make the main kernel's partial store `st.global.L2::evict_last` so those 4.5 MB survive the rest of the KV stream:
```
// tmp_v: two float4 stores per thread (vec_size 8), tmp_s: one float per thread
asm volatile("st.global.L2::evict_last.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
asm volatile("st.global.L2::evict_last.f32 [%0], %1;" :: "l"(lse_ptr), "f"(val) : "memory");
```
Keep the values and addresses identical to the current `st.o.cast_store(...)` / `lse[...] = st.get_lse()` writes (same layout, same `tz == 0` guard, same `n_b == 1` direct-`out` path that skips the partial store). Do not add any fence, atomic, or `__syncthreads`; do not change the merge kernel's mapping or unrolling.

## Do NOT change
`NUM_STAGES_SMEM = 2`, the uint32 page offsets, `kPA_CHUNK_TOKENS = 4096`, the grid `dim3(chunks_per_seq, num_kv_heads, batch)`, the uniform early return, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, `compute_qk`, `update_local_state`, `sync_state`, the lean register-only merge kernel (`__ldcg`, V by group-local head, S by global head), two launches, no `__launch_bounds__`, `launch_paged_attention`'s signature and the literal kernel name.

## Verify and report
- Main kernel: `Duration` within 2.531-2.536 ms (any larger change means the hot loop was altered), `dram__bytes_read.sum` should DROP to about 2.2281 GB (the partial read now hits L2) and `dram__bytes_write.sum` may stay ~4.5 MB, `lts__t_sector_hit_rate.pct` should rise above 0.21%.
- `launch__registers_per_thread <= 56`, `Local Memory Spilling Requests == 0`, `launch__grid_size == 2048`.
- Harness total vs round 14's 2.542 ms, and the merge kernel's own `Duration` if you can see it.
- Run memcheck before submitting (the inline-asm stores are the risk).

## Pitfalls
- `createpolicy` must be executed once per thread and its 64-bit result kept in a register; do not recompute it inside the loop (it would add an instruction per load).
- The `"l"` constraint is for 64-bit operands: the policy is `uint64_t`, the addresses are pointers.
- If `.L2::cache_hint` is rejected by the assembler for the `.L2::128B` combination, keep `L2::128B` off and use `cp.async.cg.shared.global.L2::cache_hint [%0], [%1], %2, %3, %4;` instead - the eviction policy is what matters, the 128 B prefetch is a minor hint.
- Do not put the policy on the merge kernel's `__ldcg` loads (they should hit L2; `__ldcg` already bypasses L1).
- If anything about the inline asm fails to build or the kernel gets slower, revert to round 14's file and report that; a 5 us idea is not worth a broken round.