## Why (measured on round 1, 2.573 ms)
`dram__bytes_read.sum = 2.232 GB` is exactly the unique K+V footprint (541K tokens x 8 kv heads x 128 dims x 2 B x 2 tensors), i.e. every KV byte is fetched from DRAM 8 times, and DRAM sits at 96.4% of peak while issue is 14%. The cause is the work decomposition: one block owns ONE kv head (`by`), so the 8 blocks that need the same K/V page (the 8 GQA groups of one sequence) each read it. Merge cost of round 1 is not the problem; the 8x read amplification is. This round: make each block own a (sequence, token-range) chunk and ALL kv heads of it, so each KV row is fetched from DRAM exactly once (8x fewer DRAM bytes), and deepen the cp.async pipeline because the new block shape has fewer warps.

## New block shape (replaces bdy=GROUP_SIZE, bdz)
- blockDim = (16, 32, 1) = 512 threads, 1 block per SM (grid = max_blocks, keep the atomic item queue and the persistent loop). Thread group `ty = threadIdx.x/16` = q head index `q = ty` (0..num_qo_heads-1, one slot per thread, no steps array); `lane = threadIdx.x%16` covers dims `lane*8 .. lane*8+7` of head dim 128.
- Warp halves then hold q heads (2w, 2w+1) = same kv head for GROUP_SIZE>=2, so K/V shared reads are broadcast.
- smem: K and V in separate buffers, `NUM_STAGES = 5` stages of `TOK = 4` tokens: `5*4*2048 B*2 = 80 KB` dynamic smem (call `cudaFuncSetAttribute(..., 80*1024)`). Layout per stage: `[kv][token][128]` halves, stage stride 4096 halves, kv stride 512 halves.
- `group = num_qo_heads / num_kv_heads`, `kv = q / group` computed per thread.
- Require num_qo_heads <= 32 (all supported cases). `static_assert` / throw otherwise.

## Loads: one cp.async per thread per buffer per stage
A token's full row (all kv heads) is 8*128 halves = 2048 B, so 128 threads cover one token and 512 threads cover 4 tokens = one stage. Per thread: `token = tid/128; kv_l = (tid/16)%8; dim_l = (tid%16)*8;`
```
t     = chunk_start + stage*TOK + token;          // token index in the sequence
valid = t < chunk_end;
page  = max(__ldg(block_table + batch_idx*max_pages_per_seq + (t>>4)), 0);
goff  = page*(16*num_kv*128) + (t&15)*(num_kv*128) + kv_l*128 + dim_l;   // halves
soff  = kv_l*512 + token*128 + dim_l;             // halves, transposed by kv head
cp_async::pred_load<128,...>(k_smem + stage_buf + soff, k_data + goff, valid);   // kNoFill
cp_async::pred_load<128,...>(v_smem + stage_buf + soff, v_data + goff, valid);   // kFillZero
cp_async::commit_group();   // ONE group per stage, K and V together
```
`stage_buf = (stage % NUM_STAGES) * 4096`. This deletes `kv_offset_smem`, `protective_get_kv_offset`, the `page_size.divmod` prologue and the `(iter+num_stages)%bdx` rotation entirely.

## Stage loop
```
prologue: issue stages 0..NUM_STAGES-2 (each: K+V, commit)
for (s = 0; s < ceil_div(chunk_size, TOK); ++s) {
  issue stage s+NUM_STAGES-1 if it has tokens;      // writes buffer (s-1)%NUM_STAGES
  cp_async::wait_group<NUM_STAGES-2>(); block.sync();
  ... compute stage s%NUM_STAGES for this thread's q head ...
  block.sync();                                     // buffer free for the next issue
}
```
Keep `state_t<8> st` (one per thread) with the round-0 per-tile online update: accumulate the 4 logits `s[j] = (valid_j ? dot : -inf) * sm_scale*log2e` with `dot = sum_i q_vec[i]*k[i]` then `shfl_xor` with offsets 8,4,2,1 (16-lane groups, mask 0x1f), take the tile max once, `o_scale = exp2(m_prev - m)`, `d = d*o_scale + sum_j exp2(s[j]-m)`, `o *= o_scale` once per stage, then `o[i] += p[j]*v[i]` for the 4 tokens. Read K as `k_smem + stage_buf + kv*512 + j*128 + lane*8` and V the same from `v_smem`. `valid_j` = `chunk_start + s*TOK + j < chunk_end` (uniform per stage).

## Keep unchanged
`launch_paged_attention` signature and the literal `paged_attention_kernel` name; the plan kernel (but it now emits ONE item per chunk: set `scratch[0] = n_chunks`, drop the `* num_kv_heads`, and set `PA_ITEMS_TARGET = 6` so `C = max(16, ceil(total_pages/(6*max_blocks)))`, giving ~6 chunks per block for load balance); the atomic-queue persistent loop and its `__syncthreads` broadcast; `tmp_v`/`tmp_s` layout `[(chunk*num_kv + kv)*group + q%group][128]` and `[(chunk*num_kv + kv)*num_qo_heads + q]`; the whole merge kernel (unchanged, it already maps item -> kv via `head_idx/group`); `state_t`, `vec_t`, `cp_async`, `math`.

## Pitfalls
- After `wait_group`, a `block.sync()` is mandatory before any thread reads the cp.async data, and a second barrier is needed before the buffer is refilled.
- Rows past a sequence's last page hold -1 in `block_table`: clamp with `max(page,0)` and rely on the `valid` predicate; K is `kNoFill` (garbage) so out-of-range logits MUST be forced to `-inf`; V is `kFillZero` so its contribution is 0.
- `chunk_start` is page aligned (sp*16) so `t>>4` / `t&15` are exact; do not use divmod.
- Do not read `k_smem` with the old `(j*bdx+tx)*vec_size` layout; rows are now per token with the kv transposed stride 512.
- Registers: budget <= 100 (`launch__registers_per_thread`); state is 10 floats, no `st[]` array, no `float s[bdy*tile]` of the old shape (only `float s[4]`).
- 512 threads with 80 KB smem means exactly 1 block/SM, 16 warps: keep the pipeline at 5 stages so the DRAM stream stays full (4 stages in flight = 64 KB per SM).

## Verify with the profile
`dram__bytes_read.sum` must fall to ~0.28 GB (8x less) while `dram__bytes_read.sum.per_second` stays near 900 GB/s and the time drops well below 1 ms. If DRAM throughput falls below 90% the pipeline is too shallow (raise NUM_STAGES); if `smsp__issue_active` rises above ~50% the kernel is now instruction bound, which is expected and is the next round's target - do not change the math.