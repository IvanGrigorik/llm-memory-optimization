# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1746

Best: round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads at 18.9147x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.45 | 1.0000x |
| 1 | round_01_uncoalesced-access+unvectorized-loads+missing-reuse | 0 | True | 0.5765 | 17.6738x |
| 2 | round_02_exposed-load-latency-synchronous-loads | 1 | True | 0.6021 | 16.8438x |
| 3 | round_03_exposed-load-latency-synchronous-loads | 1 | True | 0.5755 | 17.6726x |
| 4 | round_04_exposed-load-latency-synchronous-loads | 3 | True | 0.5724 | 17.8105x |
| 5 | round_05_exposed-load-latency-synchronous-loads | 4 | True | 0.5509 | 18.4368x |
| 6 | round_06_exposed-load-latency-synchronous-loads | 5 | True | 0.5847 | 17.3792x |
| 7 | round_07_unvectorized-loads+exposed-load-latency-synchronous-loads | 5 | True | 0.5478 | 18.5953x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 7 | True | 0.5417 | 18.7117x |
| 9 | round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 8 | True | 0.5416 | 18.9147x |
| 10 | round_10_producer-consumer-conflicts | 9 | True | 0.5417 | 18.7581x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 58,
  "gpu_invocations": 452,
  "cost_usd": 0.17464300000000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1005.3413074580021,
  "input_tokens": 870790,
  "output_tokens": 175128,
  "reasoning_tokens": 126712,
  "reasoning_tokens_reported_responses": 58,
  "reasoning_tokens_missing_responses": 0
}
```
