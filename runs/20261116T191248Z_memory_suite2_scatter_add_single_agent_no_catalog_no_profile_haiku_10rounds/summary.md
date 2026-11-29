# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.1970

Best: round_09_software-pipelined-offset-prefetch+fused-heavy-and-light-row-pass+warp-aggregated-histogram-atomics+global-counting-sort-by-row at 1.3141x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.548 | 1.0000x |
| 1 | round_01_warp-per-row-coalesced-access+batched-loads-for-ilp+fewer-redundant-index-loads+removed-per-element-division | - | True | 4.707 | 0.9663x |
| 2 | round_02_tile-level-index-dedup-via-sort+segmented-in-register-reduction+one-atomic-per-unique-index+coalesced-float4-grad-loads | - | True | 3.978 | 1.1427x |
| 3 | round_03_larger-tile-for-more-dedup+tile-level-index-dedup-via-sort+one-atomic-per-unique-index+compact-uint16-shared-metadata | - | True | 4.048 | 1.1233x |
| 4 | round_04_global-counting-sort-by-row+atomic-free-single-table-write-per-row+hot-row-splitting-into-items+exclusive-scan-and-scatter | - | True | 3.734 | 1.2166x |
| 5 | round_05_warp-aggregated-histogram-atomics+global-counting-sort-by-row+atomic-free-single-table-write-per-row+hot-row-splitting-into-items | - | True | 3.531 | 1.2880x |
| 6 | round_06_fused-heavy-and-light-row-pass+pre-zeroed-heavy-rows+warp-aggregated-histogram-atomics+global-counting-sort-by-row | - | True | 3.464 | 1.3115x |
| 7 | round_07_fused-heavy-and-light-row-pass+warp-aggregated-histogram-atomics+global-counting-sort-by-row+pre-zeroed-heavy-rows | - | True | 3.466 | 1.3114x |
| 8 | round_08_software-pipelined-offset-prefetch+fused-heavy-and-light-row-pass+warp-aggregated-histogram-atomics+global-counting-sort-by-row | - | True | 3.468 | 1.3109x |
| 9 | round_09_software-pipelined-offset-prefetch+fused-heavy-and-light-row-pass+warp-aggregated-histogram-atomics+global-counting-sort-by-row | - | True | 3.46 | 1.3141x |
| 10 | round_10_software-pipelined-offset-prefetch+fused-heavy-and-light-row-pass+warp-aggregated-histogram-atomics+global-counting-sort-by-row | - | True | 3.467 | 1.3113x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 17,
  "gpu_invocations": 453,
  "cost_usd": 0.19702909999999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 997.2932926240028,
  "input_tokens": 1309586,
  "output_tokens": 132141,
  "reasoning_tokens": 67758,
  "reasoning_tokens_reported_responses": 17,
  "reasoning_tokens_missing_responses": 0
}
```
