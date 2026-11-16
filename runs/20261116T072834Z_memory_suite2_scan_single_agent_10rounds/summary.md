# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1811

Best: round_08_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange at 2.2256x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.863 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access | - | True | 3.217 | 1.8205x |
| 2 | round_02_global-atomics-and-cross-block-exchange+unvectorized-loads+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 4.363 | 1.3437x |
| 3 | round_03_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 4.896 | 1.1971x |
| 4 | round_04_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | - | True | 4.44 | 1.3196x |
| 5 | round_05_global-atomics-and-cross-block-exchange+missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 2.68 | 2.1870x |
| 6 | round_06_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 2.692 | 2.1774x |
| 7 | round_07_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 2.712 | 2.1614x |
| 8 | round_08_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 2.635 | 2.2256x |
| 9 | round_09_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 2.653 | 2.2107x |
| 10 | round_10_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange+missing-reuse+unvectorized-loads | - | True | 2.688 | 2.1819x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 13,
  "gpu_invocations": 464,
  "cost_usd": 0.18107019,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1333.003453606012,
  "input_tokens": 1384308,
  "output_tokens": 154449,
  "reasoning_tokens": 124911,
  "reasoning_tokens_reported_responses": 13,
  "reasoning_tokens_missing_responses": 0
}
```
