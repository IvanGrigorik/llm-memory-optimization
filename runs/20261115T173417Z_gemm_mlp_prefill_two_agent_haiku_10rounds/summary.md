# Optimization result

Benchmark: gemm_mlp_prefill
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1339

Best: round_09_producer-consumer-conflicts at 5.2553x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 131.8 | 1.0000x |
| 1 | round_01_missing-reuse+bank-conflicts+unvectorized-loads+exposed-load-latency-synchronous-loads | 0 | True | 31.75 | 4.8686x |
| 2 | round_02_producer-consumer-conflicts+missing-reuse | 1 | True | 32.9 | 4.9008x |
| 3 | round_03_producer-consumer-conflicts | 1 | True | 34.36 | 4.7578x |
| 4 | round_04_producer-consumer-conflicts | 1 | True | 34.6 | 4.7412x |
| 5 | round_05_producer-consumer-conflicts | 2 | True | 34.33 | 4.8164x |
| 6 | round_06_bank-conflicts+producer-consumer-conflicts | 2 | True | 33.51 | 4.9145x |
| 7 | round_07_missing-reuse | 1 | True | 31.75 | 5.2138x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 7 | True | 31.89 | 5.1751x |
| 9 | round_09_producer-consumer-conflicts | 7 | True | 31.82 | 5.2553x |
| 10 | round_10_missing-reuse | 9 | True | 34.46 | 4.8523x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 47,
  "gpu_invocations": 322,
  "cost_usd": 0.13394579999999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1338.8138044789994,
  "input_tokens": 565698,
  "output_tokens": 154752,
  "reasoning_tokens": 103795,
  "reasoning_tokens_reported_responses": 47,
  "reasoning_tokens_missing_responses": 0
}
```
