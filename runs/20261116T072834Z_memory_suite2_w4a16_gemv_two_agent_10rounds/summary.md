# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3105

Best: round_05_exposed-load-latency-synchronous-loads+uncoalesced-access at 18.7975x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.43 | 1.0000x |
| 1 | round_01_uncoalesced-access+missing-reuse+unvectorized-loads | 0 | True | 0.8232 | 12.6014x |
| 2 | round_02_exposed-load-latency-synchronous-loads+uncoalesced-access+missing-reuse | 1 | True | 0.5598 | 18.4353x |
| 3 | round_03_exposed-load-latency-synchronous-loads+uncoalesced-access+bank-conflicts | 2 | True | 0.5837 | 17.6585x |
| 4 | round_04_exposed-load-latency-synchronous-loads+uncoalesced-access | 2 | True | 0.5948 | 17.4003x |
| 5 | round_05_exposed-load-latency-synchronous-loads+uncoalesced-access | 2 | True | 0.5487 | 18.7975x |
| 6 | round_06_producer-consumer-conflicts+uncoalesced-access | 5 | True | 0.5616 | 18.4099x |
| 7 | round_07_exposed-load-latency-synchronous-loads+uncoalesced-access | 5 | True | 3.824 | 2.7005x |
| 8 | round_08_exposed-load-latency-synchronous-loads+uncoalesced-access | 5 | True | 0.5703 | 18.0514x |
| 9 | round_09_uncoalesced-access+exposed-load-latency-synchronous-loads | 5 | True | 0.5745 | 17.9484x |
| 10 | round_10_exposed-load-latency-synchronous-loads+uncoalesced-access | 5 | True | 0.5755 | 17.9085x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 74,
  "gpu_invocations": 452,
  "cost_usd": 0.3104796799999999,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4942.927624429984,
  "input_tokens": 1446601,
  "output_tokens": 573853,
  "reasoning_tokens": 533433,
  "reasoning_tokens_reported_responses": 74,
  "reasoning_tokens_missing_responses": 0
}
```
