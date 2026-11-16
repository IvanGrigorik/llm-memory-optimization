# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1577

Best: round_05_unfused-kernels-intermediate-round-trips-dram at 2.2709x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.846 | 1.0000x |
| 1 | round_01_unfused-kernels-intermediate-round-trips-dram+unvectorized-loads+bank-conflicts | 0 | True | 3.16 | 1.8558x |
| 2 | round_02_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 1 | True | 3.246 | 1.8061x |
| 3 | round_03_exposed-load-latency-synchronous-loads | 1 | True | 3.183 | 1.8427x |
| 4 | round_04_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 1 | True | 3.2 | 1.8321x |
| 5 | round_05_unfused-kernels-intermediate-round-trips-dram | 1 | True | 2.582 | 2.2709x |
| 6 | round_06_exposed-load-latency-synchronous-loads | 5 | True | 2.723 | 2.1561x |
| 7 | round_07_exposed-load-latency-synchronous-loads | 5 | True | 2.765 | 2.1205x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 5 | True | 2.69 | 2.1810x |
| 9 | round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 5 | True | 4.813 | 1.2191x |
| 10 | round_10_exposed-load-latency-synchronous-loads | 5 | True | 2.633 | 2.2275x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 50,
  "gpu_invocations": 483,
  "cost_usd": 0.15765070000000003,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1039.391253602982,
  "input_tokens": 682212,
  "output_tokens": 178859,
  "reasoning_tokens": 124437,
  "reasoning_tokens_reported_responses": 50,
  "reasoning_tokens_missing_responses": 0
}
```
