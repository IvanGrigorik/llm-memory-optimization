# Optimization result

Benchmark: memory_w4a16_gemm_m64
Status: running
Reason: Original validated and measured
Mode: profiler_guided
Estimated model cost: $1.0197

Best: round_06_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+unvectorized-loads at 66.6745x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.471 | 1.0000x |
| 1 | round_01_missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts | 0 | True | 0.2324 | 23.3855x |
| 2 | round_02_over-wide-data-types+exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse+uncoalesced-access | 1 | True | 0.1249 | 43.8124x |
| 3 | round_03_exposed-load-latency-synchronous-loads+bank-conflicts+unvectorized-loads+missing-reuse+producer-consumer-conflicts | 2 | True | 0.09216 | 55.3389x |
| 4 | round_04_producer-consumer-conflicts+missing-reuse+bank-conflicts+exposed-load-latency-synchronous-loads+unfused-kernels-intermediate-round-trips-dram | 3 | True | 0.08294 | 65.5309x |
| 5 | round_05_producer-consumer-conflicts+missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts | 4 | True | 0.13 | 40.4882x |
| 6 | round_06_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+unvectorized-loads | 4 | True | 0.08174 | 66.6745x |
| 7 | round_07_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+unvectorized-loads | 6 | True | 0.08762 | 62.2670x |
| 8 | round_08_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts | 7 | True | 0.1048 | 51.8852x |
| 9 | round_09_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts+unvectorized-loads | 7 | True | 0.08294 | 65.7963x |
| 10 | round_10_producer-consumer-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | 9 | True | 0.125 | 43.7492x |
| 11 | round_11_missing-reuse+producer-consumer-conflicts+uncoalesced-access+exposed-load-latency-synchronous-loads | 9 | True | 0.08602 | 59.3631x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 179,
  "gpu_invocations": 191,
  "cost_usd": 1.0197185180000001,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 6773.1196190249975,
  "input_tokens": 7142812,
  "output_tokens": 1087493,
  "reasoning_tokens": 955851,
  "reasoning_tokens_reported_responses": 178,
  "reasoning_tokens_missing_responses": 0
}
```
