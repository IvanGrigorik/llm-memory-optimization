# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1456

Best: round_05_exposed-load-latency-synchronous-loads+missing-reuse at 2.2815x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.864 | 1.0000x |
| 1 | round_01_unfused-kernels-intermediate-round-trips-dram+unvectorized-loads | - | True | 3.157 | 1.8569x |
| 2 | round_02_exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 3.155 | 1.8588x |
| 3 | round_03_exposed-load-latency-synchronous-loads+unfused-kernels-intermediate-round-trips-dram | - | True | 2.597 | 2.2586x |
| 4 | round_04_exposed-load-latency-synchronous-loads | - | True | 2.784 | 2.1081x |
| 5 | round_05_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.573 | 2.2815x |
| 6 | round_06_exposed-load-latency-synchronous-loads | - | True | 2.631 | 2.2311x |
| 7 | round_07_exposed-load-latency-synchronous-loads | - | True | 2.598 | 2.2606x |
| 8 | round_08_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 3.781 | 1.5524x |
| 9 | round_09_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 2.645 | 2.2195x |
| 10 | round_10_exposed-load-latency-synchronous-loads | - | True | 2.6 | 2.2592x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 13,
  "gpu_invocations": 464,
  "cost_usd": 0.1456067,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 614.5849154699827,
  "input_tokens": 1018327,
  "output_tokens": 87548,
  "reasoning_tokens": 42454,
  "reasoning_tokens_reported_responses": 13,
  "reasoning_tokens_missing_responses": 0
}
```
