# Optimization result

Benchmark: gemm_decode_m32
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3070

Best: round_10_producer-consumer-conflicts+exposed-load-latency-synchronous-loads at 1.5922x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.8606 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads+bank-conflicts | 0 | True | 0.5417 | 1.5066x |
| 2 | round_02_producer-consumer-conflicts+missing-reuse | 1 | True | 0.5642 | 1.4465x |
| 3 | round_03_producer-consumer-conflicts | 1 | True | 0.5459 | 1.5793x |
| 4 | round_04_missing-reuse+producer-consumer-conflicts | 3 | True | 0.5473 | 1.5735x |
| 5 | round_05_producer-consumer-conflicts+uncoalesced-access | 3 | True | 0.5468 | 1.4866x |
| 6 | round_06_missing-reuse+producer-consumer-conflicts | 3 | True | 0.5427 | 1.4979x |
| 7 | round_07_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 3 | True | 0.5612 | 1.4543x |
| 8 | round_08_producer-consumer-conflicts+uncoalesced-access | 6 | True | 0.5427 | 1.5886x |
| 9 | round_09_producer-consumer-conflicts | 8 | True | 0.5396 | 1.5901x |
| 10 | round_10_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 9 | True | 0.5393 | 1.5922x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 75,
  "gpu_invocations": 332,
  "cost_usd": 0.3070358620000001,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4240.874511072994,
  "input_tokens": 1394090,
  "output_tokens": 579643,
  "reasoning_tokens": 535440,
  "reasoning_tokens_reported_responses": 75,
  "reasoning_tokens_missing_responses": 0
}
```
