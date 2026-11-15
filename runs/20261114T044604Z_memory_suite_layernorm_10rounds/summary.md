# Optimization result

Benchmark: kernelbench_l1_40_layernorm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3184

Best: round_05_global-atomics-and-cross-block-exchange+missing-reuse+exposed-load-latency-synchronous-loads at 8.1348x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 7.187 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+global-atomics-and-cross-block-exchange | 0 | True | 17.36 | 0.4030x |
| 2 | round_02_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 1 | True | 1.021 | 7.1068x |
| 3 | round_03_missing-reuse+exposed-load-latency-synchronous-loads | 2 | True | 0.8757 | 7.9911x |
| 4 | round_04_missing-reuse+exposed-load-latency-synchronous-loads | 3 | True | 1.002 | 6.9775x |
| 5 | round_05_global-atomics-and-cross-block-exchange+missing-reuse+exposed-load-latency-synchronous-loads | 3 | True | 0.8919 | 8.1348x |
| 6 | round_06_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 5 | True | 1.237 | 5.6441x |
| 7 | round_07_missing-reuse+exposed-load-latency-synchronous-loads | 5 | True | 0.8877 | 7.8763x |
| 8 | round_08_missing-reuse+exposed-load-latency-synchronous-loads | 7 | True | 0.9411 | 7.4331x |
| 9 | round_09_missing-reuse+exposed-load-latency-synchronous-loads | 5 | True | 0.896 | 7.8303x |
| 10 | round_10_missing-reuse+exposed-load-latency-synchronous-loads | 5 | True | 0.9789 | 7.1227x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 78,
  "gpu_invocations": 550,
  "cost_usd": 0.3184301259999999,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4965.372849005973,
  "input_tokens": 1597550,
  "output_tokens": 550579,
  "reasoning_tokens": 475317,
  "reasoning_tokens_reported_responses": 78,
  "reasoning_tokens_missing_responses": 0
}
```
