# Optimization result

Benchmark: gemm_mlp_prefill
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2264

Best: round_10_producer-consumer-conflicts+bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads at 5.3099x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 165.7 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 34.97 | 4.6250x |
| 2 | round_02_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 33.23 | 4.8657x |
| 3 | round_03_producer-consumer-conflicts+missing-reuse+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 32.06 | 5.1300x |
| 4 | round_04_producer-consumer-conflicts+bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 34.66 | 4.8179x |
| 5 | round_05_producer-consumer-conflicts+bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 32.09 | 5.1257x |
| 6 | round_06_producer-consumer-conflicts+bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 31.28 | 5.2310x |
| 7 | round_07_missing-reuse+producer-consumer-conflicts+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 31.78 | 5.0979x |
| 8 | round_08_producer-consumer-conflicts+bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 31.1 | 5.2510x |
| 9 | round_09_producer-consumer-conflicts+bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 31.64 | 5.2458x |
| 10 | round_10_producer-consumer-conflicts+bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 31.56 | 5.3099x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 352,
  "cost_usd": 0.22639685599999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1934.9406018470036,
  "input_tokens": 1728007,
  "output_tokens": 194055,
  "reasoning_tokens": 146426,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
