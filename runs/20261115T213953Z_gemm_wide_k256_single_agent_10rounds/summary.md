# Optimization result

Benchmark: gemm_wide_k256
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2652

Best: round_10_unvectorized-loads+missing-reuse+bank-conflicts+producer-consumer-conflicts at 2.6470x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 18.63 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse+producer-consumer-conflicts | - | True | 7.545 | 2.4372x |
| 2 | round_02_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+unvectorized-loads | - | True | 8.633 | 2.1299x |
| 3 | round_03_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 9.248 | 1.9996x |
| 4 | round_04_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 8.343 | 2.2333x |
| 5 | round_05_unvectorized-loads+bank-conflicts+missing-reuse | - | True | 8.558 | 2.1769x |
| 6 | round_06_bank-conflicts+unvectorized-loads+missing-reuse | - | True | 8.609 | 2.1926x |
| 7 | round_07_unvectorized-loads+missing-reuse+bank-conflicts | - | True | 8.44 | 2.2306x |
| 8 | round_08_unvectorized-loads+missing-reuse+producer-consumer-conflicts+bank-conflicts | - | True | 8.193 | 2.3347x |
| 9 | round_09_unvectorized-loads+missing-reuse+bank-conflicts | - | True | 7.562 | 2.4963x |
| 10 | round_10_unvectorized-loads+missing-reuse+bank-conflicts+producer-consumer-conflicts | - | True | 7.227 | 2.6470x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 342,
  "cost_usd": 0.265184374,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1721.847350019998,
  "input_tokens": 2108273,
  "output_tokens": 199230,
  "reasoning_tokens": 161847,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
