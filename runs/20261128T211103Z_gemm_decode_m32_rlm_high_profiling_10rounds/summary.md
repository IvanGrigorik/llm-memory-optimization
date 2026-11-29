# Optimization result

Benchmark: gemm_decode_m32
Status: baseline_complete
Reason: Original validated and measured
Mode: profiler_guided
Estimated model cost: $0.0000

Best: round_00_baseline at 1.0000x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.8294 | 1.0000x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 0,
  "gpu_invocations": 12,
  "cost_usd": 0.0,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 6.0143109960481524,
  "input_tokens": 0,
  "output_tokens": 0,
  "reasoning_tokens": null,
  "reasoning_tokens_reported_responses": 0,
  "reasoning_tokens_missing_responses": 0
}
```
