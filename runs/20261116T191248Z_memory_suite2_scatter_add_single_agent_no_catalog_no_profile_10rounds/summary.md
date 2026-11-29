# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.3400

Best: round_10_c-threshold-pre-filter+4-counter-replicas+pre-seeded-per-block-shared-hot-table+streaming-ldcs-grad-reads at 1.3524x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.747 | 1.0000x |
| 1 | round_01_count-pass-plus-singleton-plain-stores+global-l2-resident-staged-hot-rows+8-way-block-replicas+coalesced-strided-128b-access | - | True | 4.53 | 1.0478x |
| 2 | round_02_per-warp-shared-accumulator-tables+hotest-wins-slot-replacement-with-flush+singleton-plain-stores+count-pass-with-replicated-counters | - | True | 4.068 | 1.1666x |
| 3 | round_03_conditional-pre-zeroing+l2-resident-staged-mid-hot-rows+per-warp-shared-hot-tables+singleton-plain-stores | - | True | 4.102 | 1.1570x |
| 4 | round_04_device-side-top-k-hot-row-list+pre-seeded-per-block-shared-accumulators+shared-hash-lookup-of-hot-rows+singleton-plain-stores | - | True | 4.038 | 1.1758x |
| 5 | round_05_true-top-k-selection-via-fine-histogram+pre-seeded-per-block-shared-accumulators+shared-hash-lookup-of-hot-rows+singleton-plain-stores | - | True | 4.038 | 1.1755x |
| 6 | round_06_streaming-ldcs-for-grad-reads+streaming-stcs-table-writes+24-warps-per-sm-for-mlp+pre-seeded-per-block-shared-hot-table | - | True | 3.597 | 1.3194x |
| 7 | round_07_two-blocks-per-sm-32-warps+two-rows-in-flight-per-warp+streaming-ldcs-stcs-hints+smaller-pre-seeded-hot-table | - | True | 3.59 | 1.3225x |
| 8 | round_08_warp-aggregated-counting+merged-collect-plus-pre-zero-pass+streaming-ldcs-stcs-hints+pre-seeded-per-block-shared-hot-table | - | True | 3.55 | 1.3369x |
| 9 | round_09_write-through-singleton-stores+ldcs-index-stream+4-counter-replicas+pre-seeded-per-block-shared-hot-table | - | True | 3.668 | 1.2944x |
| 10 | round_10_c-threshold-pre-filter+4-counter-replicas+pre-seeded-per-block-shared-hot-table+streaming-ldcs-grad-reads | - | True | 3.51 | 1.3524x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 17,
  "gpu_invocations": 496,
  "cost_usd": 0.34001639,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4226.937562783976,
  "input_tokens": 2653522,
  "output_tokens": 272011,
  "reasoning_tokens": 218749,
  "reasoning_tokens_reported_responses": 17,
  "reasoning_tokens_missing_responses": 0
}
```
