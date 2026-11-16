# Optimization result

Benchmark: gemm_wide_k256
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.0962

Best: round_07_missing-reuse+exposed-load-latency-synchronous-loads at 2.4209x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 19.39 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts | - | True | 9.255 | 2.0673x |
| 2 | round_02_bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 9.207 | 2.1060x |
| 3 | round_03_missing-reuse+unvectorized-loads | - | True | 9.276 | 2.0903x |
| 4 | round_04_bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 8.837 | 2.2245x |
| 5 | round_05_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 9.187 | 2.1107x |
| 6 | round_06_missing-reuse+exposed-load-latency-synchronous-loads | - | True | 9.095 | 2.1478x |
| 7 | round_07_missing-reuse+exposed-load-latency-synchronous-loads | - | True | 8.044 | 2.4209x |
| 8 | round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | - | True | 8.397 | 2.3388x |
| 9 | round_09_missing-reuse+exposed-load-latency-synchronous-loads | - | True | 8.293 | 2.3704x |
| 10 | round_10_bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 8.281 | 2.3741x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 322,
  "cost_usd": 0.09615610000000001,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 595.8429036310044,
  "input_tokens": 687111,
  "output_tokens": 54890,
  "reasoning_tokens": 22322,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
