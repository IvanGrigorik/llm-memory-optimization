# Optimization result

Benchmark: memory_w4a16_gemm
Status: failed
Reason: litellm.RateLimitError: RateLimitError: OpenAIException - Model busy, retry later
Mode: profiler_guided
Estimated model cost: $1.1396

Best: round_03_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange at 18.2345x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.1732 | 1.0000x |
| 1 | round_01_uncoalesced-access+unvectorized-loads+exposed-load-latency-synchronous-loads+missing-reuse | 0 | True | 0.04403 | 9.0412x |
| 2 | round_02_missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts | 1 | True | 0.04608 | 16.6753x |
| 3 | round_03_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | 2 | True | 0.04474 | 18.2345x |
| 4 | round_04_uncoalesced-access+exposed-load-latency-synchronous-loads+unvectorized-loads | 3 | True | 0.04403 | 18.2118x |
| 5 | round_05_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | 4 | True | 0.04608 | 16.3660x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 215,
  "gpu_invocations": 319,
  "cost_usd": 1.1395976059999993,
  "llm_retries": 6,
  "llm_failed_attempts": 7,
  "elapsed_seconds": 13540.985957305878,
  "input_tokens": 6875590,
  "output_tokens": 1584319,
  "reasoning_tokens": 1425674,
  "reasoning_tokens_reported_responses": 208,
  "reasoning_tokens_missing_responses": 0
}
```
