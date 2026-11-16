# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2792

Best: round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads at 2.1759x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.875 | 1.0000x |
| 1 | round_01_unfused-kernels-intermediate-round-trips-dram+uncoalesced-access+bank-conflicts | 0 | True | 4.635 | 1.2644x |
| 2 | round_02_global-atomics-and-cross-block-exchange+unfused-kernels-intermediate-round-trips-dram+exposed-load-latency-synchronous-loads | 1 | True | 3.217 | 1.8207x |
| 3 | round_03_uncoalesced-access+global-atomics-and-cross-block-exchange | 2 | True | 3.246 | 1.8061x |
| 4 | round_04_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 3 | True | 3.258 | 1.7987x |
| 5 | round_05_producer-consumer-conflicts+global-atomics-and-cross-block-exchange | 2 | True | 2.729 | 2.1470x |
| 6 | round_06_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 5 | True | 2.721 | 2.1526x |
| 7 | round_07_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 6 | True | 2.705 | 2.1646x |
| 8 | round_08_producer-consumer-conflicts+global-atomics-and-cross-block-exchange | 7 | True | 2.695 | 2.1739x |
| 9 | round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 8 | True | 2.693 | 2.1759x |
| 10 | round_10_producer-consumer-conflicts+global-atomics-and-cross-block-exchange | 9 | True | 2.693 | 2.1751x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 77,
  "gpu_invocations": 464,
  "cost_usd": 0.27923306600000003,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3719.8348132770043,
  "input_tokens": 1451008,
  "output_tokens": 466103,
  "reasoning_tokens": 415852,
  "reasoning_tokens_reported_responses": 77,
  "reasoning_tokens_missing_responses": 0
}
```
