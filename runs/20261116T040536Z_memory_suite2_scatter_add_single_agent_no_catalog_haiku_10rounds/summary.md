# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2727

Best: round_09_hot-row-warp-span-128+fused-block-offset-scan+8-entry-gathers-in-cold-row-kernel+packed-int2-sorted-entries at 1.3306x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.752 | 1.0000x |
| 1 | round_01_counting-sort-by-row+owner-computes-row-warps-no-atomics+hot-row-chunked-atomic-flush+warp-aggregated-atomics-via-match-any | - | True | 3.654 | 1.2996x |
| 2 | round_02_packed-int2-sorted-entries+float4-gathers-in-hot-row-kernel+owner-computes-row-warps-no-atomics+warp-aggregated-atomics-via-match-any | - | True | 3.586 | 1.3239x |
| 3 | round_03_split-counters-to-cut-hot-row-atomics+packed-int2-sorted-entries+float4-gathers-in-hot-row-kernel+owner-computes-row-warps-no-atomics | - | True | 3.649 | 1.3012x |
| 4 | round_04_16-entry-gathers-in-hot-row-kernel+packed-int2-sorted-entries+owner-computes-row-warps-no-atomics+counting-sort-by-row | - | True | 3.582 | 1.3251x |
| 5 | round_05_8-entry-gathers-in-cold-row-kernel+16-entry-gathers-in-hot-row-kernel+packed-int2-sorted-entries+owner-computes-row-warps-no-atomics | - | True | 3.576 | 1.3290x |
| 6 | round_06_fused-block-offset-scan+8-entry-gathers-in-cold-row-kernel+16-entry-gathers-in-hot-row-kernel+packed-int2-sorted-entries | - | True | 3.574 | 1.3301x |
| 7 | round_07_hot-row-warp-span-512+fused-block-offset-scan+8-entry-gathers-in-cold-row-kernel+packed-int2-sorted-entries | - | True | 3.577 | 1.3298x |
| 8 | round_08_cold-hot-threshold-tuning+fused-block-offset-scan+8-entry-gathers-in-cold-row-kernel+packed-int2-sorted-entries | - | True | 3.578 | 1.3282x |
| 9 | round_09_hot-row-warp-span-128+fused-block-offset-scan+8-entry-gathers-in-cold-row-kernel+packed-int2-sorted-entries | - | True | 3.572 | 1.3306x |
| 10 | round_10_hot-row-warp-span-64+fused-block-offset-scan+8-entry-gathers-in-cold-row-kernel+packed-int2-sorted-entries | - | True | 3.579 | 1.3279x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 18,
  "gpu_invocations": 464,
  "cost_usd": 0.27268270000000006,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1059.0082497020048,
  "input_tokens": 2003577,
  "output_tokens": 144650,
  "reasoning_tokens": 75882,
  "reasoning_tokens_reported_responses": 18,
  "reasoning_tokens_missing_responses": 0
}
```
