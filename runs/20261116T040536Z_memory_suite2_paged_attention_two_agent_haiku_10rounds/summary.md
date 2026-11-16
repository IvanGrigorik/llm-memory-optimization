# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1442

Best: round_05_bank-conflicts at 4.2071x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 11.09 | 1.0000x |
| 1 | round_01_missing-reuse+unvectorized-loads | 0 | True | 2.639 | 4.2004x |
| 2 | round_02_exposed-load-latency-synchronous-loads | 1 | True | 2.642 | 4.0364x |
| 3 | round_03_exposed-load-latency-synchronous-loads | 1 | True | 2.642 | 4.0894x |
| 4 | round_04_exposed-load-latency-synchronous-loads | 1 | True | 2.642 | 4.0449x |
| 5 | round_05_bank-conflicts | 1 | True | 2.639 | 4.2071x |
| 6 | round_06_unfused-kernels-intermediate-round-trips-dram+global-atomics-and-cross-block-exchange | 5 | True | 2.655 | 4.1502x |
| 7 | round_07_exposed-load-latency-synchronous-loads | 5 | True | 2.641 | 4.0761x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 5 | True | 2.639 | 4.1628x |
| 9 | round_09_exposed-load-latency-synchronous-loads | 5 | True | 2.644 | 4.0710x |
| 10 | round_10_exposed-load-latency-synchronous-loads | 5 | True | 2.639 | 3.9714x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 45,
  "gpu_invocations": 464,
  "cost_usd": 0.1441658,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3706.8960918120138,
  "input_tokens": 569318,
  "output_tokens": 174468,
  "reasoning_tokens": 112829,
  "reasoning_tokens_reported_responses": 45,
  "reasoning_tokens_missing_responses": 0
}
```
