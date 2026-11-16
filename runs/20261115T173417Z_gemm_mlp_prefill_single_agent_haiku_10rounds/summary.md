# Optimization result

Benchmark: gemm_mlp_prefill
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1707

Best: round_08_missing-reuse at 5.5222x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 171 | 1.0000x |
| 1 | round_01_bank-conflicts+unvectorized-loads+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 33.6 | 4.9750x |
| 2 | round_02_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 33.65 | 4.9044x |
| 3 | round_03_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 32.39 | 5.1206x |
| 4 | round_04_missing-reuse | - | True | 30.69 | 5.4073x |
| 5 | round_05_missing-reuse | - | True | 31.11 | 5.4862x |
| 6 | round_06_missing-reuse | - | True | 32.72 | 5.2593x |
| 7 | round_07_missing-reuse | - | True | 31.3 | 5.5112x |
| 8 | round_08_missing-reuse | - | True | 31.19 | 5.5222x |
| 9 | round_09_uncoalesced-access+unvectorized-loads+bank-conflicts | - | True | 31.38 | 5.4204x |
| 10 | round_10_missing-reuse+uncoalesced-access | - | True | 31.64 | 5.4514x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 322,
  "cost_usd": 0.1706604,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1043.6729420779993,
  "input_tokens": 1237424,
  "output_tokens": 93836,
  "reasoning_tokens": 40400,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
