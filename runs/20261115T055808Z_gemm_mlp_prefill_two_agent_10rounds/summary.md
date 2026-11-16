# Optimization result

Benchmark: gemm_mlp_prefill
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3105

Best: round_01_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts at 4.4480x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 171.4 | 1.0000x |
| 1 | round_01_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts | 0 | True | 36.24 | 4.4480x |
| 2 | round_02_bank-conflicts+producer-consumer-conflicts | 1 | True | 39.3 | 4.0956x |
| 3 | round_03_bank-conflicts+producer-consumer-conflicts | 1 | True | 38.87 | 4.0967x |
| 4 | round_04_exposed-load-latency-synchronous-loads+bank-conflicts | 1 | True | 36.62 | 4.3201x |
| 5 | round_05_producer-consumer-conflicts+uncoalesced-access | 4 | True | 37.93 | 4.0808x |
| 6 | round_06_missing-reuse+producer-consumer-conflicts | 4 | True | 36.66 | 4.2774x |
| 7 | round_07_exposed-load-latency-synchronous-loads+missing-reuse | 4 | True | 38.42 | 4.0926x |
| 8 | round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 6 | True | 36.41 | 4.2932x |
| 9 | round_09_exposed-load-latency-synchronous-loads+missing-reuse | 8 | True | 38.07 | 4.1411x |
| 10 | round_10_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 8 | True | 36.47 | 4.3145x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 81,
  "gpu_invocations": 322,
  "cost_usd": 0.31050173000000003,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4131.251307874889,
  "input_tokens": 1543366,
  "output_tokens": 541673,
  "reasoning_tokens": 488760,
  "reasoning_tokens_reported_responses": 80,
  "reasoning_tokens_missing_responses": 0
}
```
