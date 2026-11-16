# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.5574

Best: round_09_unvectorized-loads+global-atomics-and-cross-block-exchange at 1.2579x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.75 | 1.0000x |
| 1 | round_01_global-atomics-and-cross-block-exchange+unvectorized-loads | 0 | True | 4.177 | 1.1365x |
| 2 | round_02_global-atomics-and-cross-block-exchange+unfused-kernels-intermediate-round-trips-dram | 1 | True | 3.958 | 1.1995x |
| 3 | round_03_unfused-kernels-intermediate-round-trips-dram+global-atomics-and-cross-block-exchange | 2 | True | 4.349 | 1.0914x |
| 4 | round_04_unfused-kernels-intermediate-round-trips-dram+exposed-load-latency-synchronous-loads | 2 | True | 4.686 | 1.0129x |
| 5 | round_05_global-atomics-and-cross-block-exchange+unfused-kernels-intermediate-round-trips-dram | 2 | True | 5.252 | 0.9039x |
| 6 | round_06_global-atomics-and-cross-block-exchange+unfused-kernels-intermediate-round-trips-dram | 2 | True | 4.188 | 1.1335x |
| 7 | round_07_global-atomics-and-cross-block-exchange+bank-conflicts+exposed-load-latency-synchronous-loads | 6 | True | 4.17 | 1.1383x |
| 8 | round_08_unfused-kernels-intermediate-round-trips-dram+global-atomics-and-cross-block-exchange+producer-consumer-conflicts | 7 | True | 4.27 | 1.1117x |
| 9 | round_09_unvectorized-loads+global-atomics-and-cross-block-exchange | 2 | True | 3.774 | 1.2579x |
| 10 | round_10_unfused-kernels-intermediate-round-trips-dram+global-atomics-and-cross-block-exchange | 9 | True | 4.161 | 1.1408x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 94,
  "gpu_invocations": 524,
  "cost_usd": 0.5574462459999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 9850.382052481014,
  "input_tokens": 2711066,
  "output_tokens": 992387,
  "reasoning_tokens": 886944,
  "reasoning_tokens_reported_responses": 94,
  "reasoning_tokens_missing_responses": 0
}
```
