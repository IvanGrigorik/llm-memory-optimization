# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2582

Best: round_07_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange at 1.2866x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.745 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+uncoalesced-access+unvectorized-loads+missing-reuse | - | True | 4.604 | 1.0309x |
| 2 | round_02_global-atomics-and-cross-block-exchange+missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 3.719 | 1.2762x |
| 3 | round_03_global-atomics-and-cross-block-exchange+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 3.699 | 1.2830x |
| 4 | round_04_global-atomics-and-cross-block-exchange+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 3.689 | 1.2866x |
| 5 | round_05_missing-reuse+global-atomics-and-cross-block-exchange+unfused-kernels-intermediate-round-trips-dram | - | True | 3.807 | 1.2469x |
| 6 | round_06_global-atomics-and-cross-block-exchange+missing-reuse+bank-conflicts | - | True | 3.69 | 1.2864x |
| 7 | round_07_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | - | True | 3.689 | 1.2866x |
| 8 | round_08_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange+missing-reuse | - | True | 3.694 | 1.2851x |
| 9 | round_09_global-atomics-and-cross-block-exchange+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 3.697 | 1.2840x |
| 10 | round_10_global-atomics-and-cross-block-exchange+missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access | - | True | 3.693 | 1.2865x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 483,
  "cost_usd": 0.258231568,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2097.2366183959966,
  "input_tokens": 1969985,
  "output_tokens": 221677,
  "reasoning_tokens": 195064,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
