# Optimization result

Benchmark: memory_histogram
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.0751

Best: round_06_missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange at 30.1074x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 9.225 | 1.0000x |
| 1 | round_01_global-atomics-and-cross-block-exchange+unvectorized-loads+bank-conflicts | - | True | 0.3062 | 30.0334x |
| 2 | round_02_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange+unvectorized-loads | - | True | 0.3062 | 30.0334x |
| 3 | round_03_missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 0.3062 | 30.0339x |
| 4 | round_04_missing-reuse+global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | - | True | 0.3055 | 30.0995x |
| 5 | round_05_missing-reuse+exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | - | True | 0.3059 | 30.0588x |
| 6 | round_06_missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 0.3054 | 30.1074x |
| 7 | round_07_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 0.3062 | 30.0334x |
| 8 | round_08_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 0.3062 | 30.0334x |
| 9 | round_09_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 0.306 | 30.0523x |
| 10 | round_10_missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | - | True | 0.3061 | 30.0429x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 10,
  "gpu_invocations": 452,
  "cost_usd": 0.075116314,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 870.6672522480367,
  "input_tokens": 556217,
  "output_tokens": 70092,
  "reasoning_tokens": 52345,
  "reasoning_tokens_reported_responses": 10,
  "reasoning_tokens_missing_responses": 0
}
```
