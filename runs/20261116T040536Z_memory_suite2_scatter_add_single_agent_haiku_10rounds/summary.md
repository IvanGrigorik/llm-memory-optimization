# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1977

Best: round_09_global-atomics-and-cross-block-exchange+bank-conflicts at 1.4138x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.748 | 1.0000x |
| 1 | round_01_global-atomics-and-cross-block-exchange+missing-reuse+unvectorized-loads | - | True | 3.572 | 1.3291x |
| 2 | round_02_global-atomics-and-cross-block-exchange+bank-conflicts+missing-reuse | - | True | 3.428 | 1.3844x |
| 3 | round_03_missing-reuse+global-atomics-and-cross-block-exchange | - | True | 3.401 | 1.3960x |
| 4 | round_04_exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 3.397 | 1.3981x |
| 5 | round_05_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | - | True | 3.374 | 1.4079x |
| 6 | round_06_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | - | True | 3.364 | 1.4125x |
| 7 | round_07_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | - | True | 3.362 | 1.4132x |
| 8 | round_08_unfused-kernels-intermediate-round-trips-dram+exposed-load-latency-synchronous-loads | - | True | 3.364 | 1.4126x |
| 9 | round_09_global-atomics-and-cross-block-exchange+bank-conflicts | - | True | 3.362 | 1.4138x |
| 10 | round_10_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | - | True | 3.362 | 1.4133x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 452,
  "cost_usd": 0.19773800000000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 913.2946591370128,
  "input_tokens": 1373815,
  "output_tokens": 120713,
  "reasoning_tokens": 57159,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
