# Optimization result

Benchmark: memory_gemm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2360

Best: round_08_uncoalesced-access+producer-consumer-conflicts+missing-reuse+bank-conflicts at 5.7256x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 2.583 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts+missing-reuse | - | True | 0.8788 | 4.1729x |
| 2 | round_02_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.7967 | 4.6028x |
| 3 | round_03_uncoalesced-access+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.7525 | 4.8742x |
| 4 | round_04_missing-reuse+producer-consumer-conflicts+uncoalesced-access+bank-conflicts | - | True | 0.6992 | 5.2431x |
| 5 | round_05_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.7107 | 5.1105x |
| 6 | round_06_uncoalesced-access+missing-reuse+producer-consumer-conflicts+bank-conflicts | - | True | 0.6871 | 5.3351x |
| 7 | round_07_uncoalesced-access+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.6729 | 5.4497x |
| 8 | round_08_uncoalesced-access+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.64 | 5.7256x |
| 9 | round_09_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.7199 | 5.0922x |
| 10 | round_10_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.7247 | 3.5742x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 452,
  "cost_usd": 0.23603711600000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2116.4494733308675,
  "input_tokens": 1644799,
  "output_tokens": 254581,
  "reasoning_tokens": 204420,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
