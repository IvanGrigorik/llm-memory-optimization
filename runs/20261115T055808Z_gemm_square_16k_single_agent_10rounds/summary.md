# Optimization result

Benchmark: gemm_square_16k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1780

Best: round_09_bank-conflicts+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse at 5.1306x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 402.4 | 1.0000x |
| 1 | round_01_bank-conflicts+exposed-load-latency-synchronous-loads+unvectorized-loads+uncoalesced-access+missing-reuse | - | True | 93.31 | 4.2501x |
| 2 | round_02_producer-consumer-conflicts+bank-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 82.24 | 4.8671x |
| 3 | round_03_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse | - | True | 86.94 | 4.6372x |
| 4 | round_04_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse | - | True | 78.07 | 5.1099x |
| 5 | round_05_uncoalesced-access+bank-conflicts+producer-consumer-conflicts+missing-reuse | - | True | 77.18 | 5.1065x |
| 6 | round_06_bank-conflicts+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 76.68 | 5.1219x |
| 7 | round_07_bank-conflicts+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 78.66 | 5.1035x |
| 8 | round_08_bank-conflicts+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 78.58 | 5.0798x |
| 9 | round_09_bank-conflicts+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 77.88 | 5.1306x |
| 10 | round_10_bank-conflicts+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access | - | True | 78.42 | 5.0906x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 322,
  "cost_usd": 0.17795388799999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2418.819440553896,
  "input_tokens": 1294825,
  "output_tokens": 173677,
  "reasoning_tokens": 140392,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
