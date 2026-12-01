# Optimization result

Benchmark: memory_paged_attention_flashinfer
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $1.1958

Best: round_20_exposed-load-latency-synchronous-loads+producer-consumer-pipeline-depth+missing-reuse at 1.0018x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 2.554 | 1.0000x |
| 1 | round_01_fused-device-side-work-plan-no-host-sync+producer-consumer-pipeline-depth+unvectorized-loads+bank-conflicts | - | True | 2.622 | 0.9738x |
| 2 | round_02_fused-device-side-work-plan-no-host-sync+producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 2.563 | 0.9963x |
| 3 | round_03_exposed-load-latency-synchronous-loads+producer-consumer-pipeline-depth+bank-conflicts+fused-device-side-work-plan-no-host-sync | - | True | 2.562 | 0.9972x |
| 4 | round_04_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-pipeline-depth+bank-conflicts | - | True | 2.561 | 0.9972x |
| 5 | round_05_uncoalesced-access+missing-reuse+producer-consumer-pipeline-depth | - | True | 2.556 | 0.9990x |
| 6 | round_06_unfused-kernels-intermediate-round-trips-dram+missing-reuse+producer-consumer-pipeline-depth | - | True | 2.591 | 0.9861x |
| 7 | round_07_uncoalesced-access+producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.554 | 0.9998x |
| 8 | round_08_missing-reuse+producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads | - | True | 2.575 | 0.9921x |
| 9 | round_09_missing-reuse+uncoalesced-access+producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads | - | True | 2.604 | 0.9806x |
| 10 | round_10_uncoalesced-access+missing-reuse+producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads | - | True | 2.629 | 0.9714x |
| 11 | round_11_missing-reuse+producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads | - | True | 2.554 | 1.0002x |
| 12 | round_12_producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.555 | 0.9996x |
| 13 | round_13_producer-consumer-pipeline-depth+missing-reuse+uncoalesced-access | - | True | 2.551 | 1.0010x |
| 14 | round_14_missing-reuse+producer-consumer-pipeline-depth+unvectorized-loads | - | True | 2.551 | 1.0013x |
| 15 | round_15_exposed-load-latency-synchronous-loads+producer-consumer-pipeline-depth+missing-reuse | - | True | 2.55 | 1.0016x |
| 16 | round_16_exposed-load-latency-synchronous-loads+producer-consumer-pipeline-depth+missing-reuse | - | True | 2.556 | 0.9995x |
| 17 | round_17_uncoalesced-access+missing-reuse+producer-consumer-pipeline-depth | - | False | - | - |
| 18 | round_18_producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.56 | 0.9978x |
| 19 | round_19_producer-consumer-pipeline-depth+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.557 | 0.9992x |
| 20 | round_20_exposed-load-latency-synchronous-loads+producer-consumer-pipeline-depth+missing-reuse | - | True | 2.551 | 1.0018x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 149,
  "gpu_invocations": 802,
  "cost_usd": 1.195840296,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 6154.349118366998,
  "input_tokens": 10742661,
  "output_tokens": 486597,
  "reasoning_tokens": 435583,
  "reasoning_tokens_reported_responses": 149,
  "reasoning_tokens_missing_responses": 0
}
```
