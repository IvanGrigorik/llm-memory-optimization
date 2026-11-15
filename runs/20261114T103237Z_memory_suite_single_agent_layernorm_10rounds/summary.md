# Optimization result

Benchmark: kernelbench_l1_40_layernorm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1683

Best: round_07_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange at 9.9427x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 7.141 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 1.035 | 6.7620x |
| 2 | round_02_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 0.7428 | 9.4183x |
| 3 | round_03_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.7066 | 9.8977x |
| 4 | round_04_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | - | True | 0.7127 | 9.8196x |
| 5 | round_05_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | - | True | 0.7457 | 9.3832x |
| 6 | round_06_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | - | True | 0.7209 | 9.7186x |
| 7 | round_07_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | - | True | 0.7035 | 9.9427x |
| 8 | round_08_exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | - | True | 0.7125 | 9.8249x |
| 9 | round_09_exposed-load-latency-synchronous-loads+missing-reuse+producer-consumer-conflicts | - | True | 0.7412 | 9.4568x |
| 10 | round_10_exposed-load-latency-synchronous-loads+missing-reuse+producer-consumer-conflicts | - | True | 0.7433 | 9.4162x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 10,
  "gpu_invocations": 452,
  "cost_usd": 0.168284522,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2070.1261571339564,
  "input_tokens": 1151413,
  "output_tokens": 188592,
  "reasoning_tokens": 144774,
  "reasoning_tokens_reported_responses": 10,
  "reasoning_tokens_missing_responses": 0
}
```
