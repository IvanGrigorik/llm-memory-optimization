# Optimization result

Benchmark: gemm_square_16k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1146

Best: round_06_missing-reuse at 5.1494x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 326.6 | 1.0000x |
| 1 | round_01_producer-consumer-conflicts+bank-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 94.5 | 4.1301x |
| 2 | round_02_bank-conflicts+producer-consumer-conflicts+exposed-load-latency-synchronous-loads | - | True | 89.22 | 4.4478x |
| 3 | round_03_producer-consumer-conflicts+bank-conflicts+missing-reuse | - | True | 82.12 | 4.8332x |
| 4 | round_04_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | - | True | 82.03 | 4.8569x |
| 5 | round_05_producer-consumer-conflicts+bank-conflicts | - | True | 77.82 | 5.0985x |
| 6 | round_06_missing-reuse | - | True | 77.02 | 5.1494x |
| 7 | round_07_uncoalesced-access+bank-conflicts | - | True | 78.36 | 5.0743x |
| 8 | round_08_missing-reuse | - | True | 80.54 | 4.9518x |
| 9 | round_09_missing-reuse+producer-consumer-conflicts | - | True | 79.09 | 5.0222x |
| 10 | round_10_bank-conflicts+producer-consumer-conflicts | - | True | 77.56 | 5.1172x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 13,
  "gpu_invocations": 322,
  "cost_usd": 0.1145955,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1706.2601020910006,
  "input_tokens": 817785,
  "output_tokens": 65634,
  "reasoning_tokens": 24289,
  "reasoning_tokens_reported_responses": 13,
  "reasoning_tokens_missing_responses": 0
}
```
