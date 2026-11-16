# Optimization result

Benchmark: gemm_wide_k256
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3124

Best: round_07_exposed-load-latency-synchronous-loads+producer-consumer-conflicts at 2.1466x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 18.88 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads+bank-conflicts | 0 | True | 9.149 | 2.0360x |
| 2 | round_02_bank-conflicts+exposed-load-latency-synchronous-loads | 1 | True | 9.053 | 2.0312x |
| 3 | round_03_producer-consumer-conflicts+bank-conflicts | 2 | True | 8.727 | 2.1070x |
| 4 | round_04_bank-conflicts+producer-consumer-conflicts | 3 | True | 8.968 | 2.0506x |
| 5 | round_05_missing-reuse+bank-conflicts | 3 | True | 8.853 | 2.0507x |
| 6 | round_06_uncoalesced-access+bank-conflicts | 3 | True | 8.604 | 2.1103x |
| 7 | round_07_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 6 | True | 8.458 | 2.1466x |
| 8 | round_08_exposed-load-latency-synchronous-loads+bank-conflicts | 7 | True | 8.458 | 2.1464x |
| 9 | round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 7 | True | 8.802 | 2.0626x |
| 10 | round_10_bank-conflicts+uncoalesced-access | 7 | True | 8.542 | 2.1254x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 74,
  "gpu_invocations": 352,
  "cost_usd": 0.312368042,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4596.688956719001,
  "input_tokens": 1393291,
  "output_tokens": 598046,
  "reasoning_tokens": 538134,
  "reasoning_tokens_reported_responses": 74,
  "reasoning_tokens_missing_responses": 0
}
```
