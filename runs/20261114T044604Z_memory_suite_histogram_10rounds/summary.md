# Optimization result

Benchmark: memory_histogram
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1938

Best: round_03_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads at 30.1342x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 9.196 | 1.0000x |
| 1 | round_01_global-atomics-and-cross-block-exchange+unvectorized-loads | 0 | True | 0.3059 | 30.0617x |
| 2 | round_02_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | 1 | True | 0.3062 | 30.0334x |
| 3 | round_03_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 1 | True | 0.3052 | 30.1342x |
| 4 | round_04_bank-conflicts+exposed-load-latency-synchronous-loads | 3 | True | 0.3055 | 29.8935x |
| 5 | round_05_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 3 | True | 0.3052 | 29.9295x |
| 6 | round_06_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | 3 | True | 0.306 | 29.8512x |
| 7 | round_07_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 3 | True | 0.3054 | 29.9074x |
| 8 | round_08_missing-reuse+exposed-load-latency-synchronous-loads | 3 | True | 0.3053 | 29.9107x |
| 9 | round_09_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 5 | True | 0.3052 | 29.9294x |
| 10 | round_10_global-atomics-and-cross-block-exchange+bank-conflicts | 3 | True | 0.3052 | 29.9295x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 76,
  "gpu_invocations": 452,
  "cost_usd": 0.19376785400000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2259.2511209249496,
  "input_tokens": 1231969,
  "output_tokens": 248418,
  "reasoning_tokens": 213653,
  "reasoning_tokens_reported_responses": 76,
  "reasoning_tokens_missing_responses": 0
}
```
