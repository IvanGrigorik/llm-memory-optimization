# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.1342

Best: round_10_split-kv-flash-decoding+fused-last-block-split-reduction+l2-evict-last-pinned-partials+page-table-index-prefetch at 4.1433x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.41 | 1.0000x |
| 1 | round_01_split-kv-flash-decoding+gqa-k-v-reuse-per-query-head-group+cp-async-double-buffered-page-staging+fp32-online-softmax-with-exp2 | - | True | 2.639 | 3.9031x |
| 2 | round_02_split-kv-flash-decoding+gqa-k-v-reuse-per-query-head-group+cp-async-double-buffered-page-staging+larger-split-chunk-less-partial-traffic | - | True | 2.695 | 3.8556x |
| 3 | round_03_split-kv-flash-decoding+gqa-k-v-reuse-per-query-head-group+cp-async-double-buffered-page-staging+kv-head-fastest-grid-for-dram-locality | - | True | 2.639 | 3.9463x |
| 4 | round_04_split-kv-flash-decoding+gqa-k-v-reuse-per-query-head-group+cp-async-double-buffered-page-staging+l2-evict-first-hint-on-k-v-stream | - | True | 2.596 | 4.0016x |
| 5 | round_05_split-kv-flash-decoding+gqa-k-v-reuse-per-query-head-group+single-buffer-stage-higher-occupancy+l2-evict-first-hint-on-k-v-stream | - | True | 2.573 | 4.0679x |
| 6 | round_06_split-kv-flash-decoding+gqa-k-v-reuse-per-query-head-group+single-buffer-stage-higher-occupancy+finer-512-token-splits-for-balance | - | True | 2.57 | 4.0966x |
| 7 | round_07_split-kv-flash-decoding+two-kv-heads-per-block-512b-rows+single-buffer-page-staging+l2-evict-first-hint-on-k-v-stream | - | True | 2.571 | 4.0709x |
| 8 | round_08_split-kv-flash-decoding+gqa-k-v-reuse-per-query-head-group+l2-evict-last-pinned-split-partials+l2-evict-first-k-v-stream | - | True | 2.557 | 4.1297x |
| 9 | round_09_split-kv-flash-decoding+page-table-index-prefetch+l2-evict-last-pinned-split-partials+single-buffer-page-staging | - | True | 2.558 | 4.1425x |
| 10 | round_10_split-kv-flash-decoding+fused-last-block-split-reduction+l2-evict-last-pinned-partials+page-table-index-prefetch | - | True | 2.606 | 4.1433x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 441,
  "cost_usd": 0.13419120399999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1424.232869881991,
  "input_tokens": 1003415,
  "output_tokens": 121961,
  "reasoning_tokens": 78480,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
