# Optimization result

Benchmark: gemm_decode_m32
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1202

Best: round_10_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+uncoalesced-access+bank-conflicts at 1.6032x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.855 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts+missing-reuse | - | True | 0.5468 | 1.5374x |
| 2 | round_02_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts | - | True | 0.5396 | 1.5954x |
| 3 | round_03_uncoalesced-access+missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 0.5394 | 1.5071x |
| 4 | round_04_uncoalesced-access+missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 0.5377 | 1.5140x |
| 5 | round_05_exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.5407 | 1.5613x |
| 6 | round_06_uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 0.5383 | 1.5931x |
| 7 | round_07_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.5376 | 1.5996x |
| 8 | round_08_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts | - | True | 0.5398 | 1.5954x |
| 9 | round_09_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 0.5396 | 1.5123x |
| 10 | round_10_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.5376 | 1.6032x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 10,
  "gpu_invocations": 322,
  "cost_usd": 0.12020092,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 874.9009124949953,
  "input_tokens": 873776,
  "output_tokens": 117588,
  "reasoning_tokens": 96353,
  "reasoning_tokens_reported_responses": 10,
  "reasoning_tokens_missing_responses": 0
}
```
