# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3750

Best: round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads at 3.9399x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.32 | 1.0000x |
| 1 | round_01_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | 0 | True | 2.758 | 3.7337x |
| 2 | round_02_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 1 | True | 2.708 | 3.8021x |
| 3 | round_03_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 2 | True | 2.655 | 3.8620x |
| 4 | round_04_producer-consumer-conflicts+global-atomics-and-cross-block-exchange | 3 | True | 2.635 | 3.9097x |
| 5 | round_05_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 4 | True | 2.631 | 3.9117x |
| 6 | round_06_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 5 | True | 2.609 | 3.9297x |
| 7 | round_07_uncoalesced-access+exposed-load-latency-synchronous-loads | 6 | True | 2.628 | 3.9168x |
| 8 | round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 6 | True | 2.612 | 3.9399x |
| 9 | round_09_uncoalesced-access+producer-consumer-conflicts | 8 | True | 2.637 | 3.9140x |
| 10 | round_10_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 8 | True | 2.657 | 3.8831x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 85,
  "gpu_invocations": 464,
  "cost_usd": 0.374984064,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4273.134513306984,
  "input_tokens": 2251896,
  "output_tokens": 524824,
  "reasoning_tokens": 436022,
  "reasoning_tokens_reported_responses": 85,
  "reasoning_tokens_missing_responses": 0
}
```
