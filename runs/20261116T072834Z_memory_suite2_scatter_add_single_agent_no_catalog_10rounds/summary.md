# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3615

Best: round_10_separate-pure-write-stream+counting-sort-by-row-id+single-write-per-table-row+warp-aggregated-atomics at 1.3151x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.752 | 1.0000x |
| 1 | round_01_counting-sort-by-row-id+single-write-per-table-row+float4-vectorized-row-gather+hardened-single-warp-scan | - | False | - | - |
| 2 | round_02_warp-per-row-float4-atomics+index-read-once-per-row+no-integer-division | - | True | 12.98 | 0.3657x |
| 3 | round_03_counting-sort-by-row-id+single-write-per-table-row+float4-vectorized-row-gather+hot-row-chunked-reduction | - | True | 4.165 | 1.1398x |
| 4 | round_04_warp-aggregated-atomics+counting-sort-by-row-id+single-write-per-table-row+hot-row-chunked-reduction | - | True | 3.803 | 1.2480x |
| 5 | round_05_int4-index-loads-in-sort-passes+warp-aggregated-atomics+counting-sort-by-row-id+single-write-per-table-row | - | True | 3.759 | 1.2628x |
| 6 | round_06_hot-reduce-profiling+4-loads-in-flight-per-lane+counting-sort-by-row-id+single-write-per-table-row | - | True | 3.703 | 1.2821x |
| 7 | round_07_full-occupancy-launch-bounds+counting-sort-by-row-id+single-write-per-table-row+warp-aggregated-atomics | - | True | 3.685 | 1.2882x |
| 8 | round_08_remove-register-spills+full-occupancy-launch-bounds+counting-sort-by-row-id+single-write-per-table-row | - | True | 3.688 | 1.2873x |
| 9 | round_09_spill-free-reduce-kernel+fused-scratch-memset+counting-sort-by-row-id+single-write-per-table-row | - | True | 3.694 | 1.2848x |
| 10 | round_10_separate-pure-write-stream+counting-sort-by-row-id+single-write-per-table-row+warp-aggregated-atomics | - | True | 3.609 | 1.3151x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 19,
  "gpu_invocations": 469,
  "cost_usd": 0.361461926,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2440.199750748987,
  "input_tokens": 2875534,
  "output_tokens": 270951,
  "reasoning_tokens": 197506,
  "reasoning_tokens_reported_responses": 19,
  "reasoning_tokens_missing_responses": 0
}
```
