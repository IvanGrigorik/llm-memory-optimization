# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2748

Best: round_06_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads at 2.2071x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.144 | 1.0000x |
| 1 | round_01_uncoalesced-access+exposed-load-latency-synchronous-loads+unvectorized-loads | 0 | True | 8.072 | 0.7653x |
| 2 | round_02_exposed-load-latency-synchronous-loads+missing-reuse | 0 | True | 2.807 | 2.1931x |
| 3 | round_03_uncoalesced-access+unvectorized-loads | 2 | True | 4.361 | 1.4133x |
| 4 | round_04_uncoalesced-access+unvectorized-loads | 2 | True | 2.805 | 2.1986x |
| 5 | round_05_exposed-load-latency-synchronous-loads | 4 | True | 2.838 | 2.1806x |
| 6 | round_06_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 4 | True | 2.787 | 2.2071x |
| 7 | round_07_uncoalesced-access+exposed-load-latency-synchronous-loads | 6 | True | 2.872 | 2.1445x |
| 8 | round_08_missing-reuse+exposed-load-latency-synchronous-loads | 6 | True | 3.064 | 2.0074x |
| 9 | round_09_exposed-load-latency-synchronous-loads | 6 | True | 2.92 | 2.1060x |
| 10 | round_10_uncoalesced-access | 6 | True | 2.858 | 2.1528x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 73,
  "gpu_invocations": 452,
  "cost_usd": 0.274815324,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4134.602792712001,
  "input_tokens": 1216797,
  "output_tokens": 529147,
  "reasoning_tokens": 487629,
  "reasoning_tokens_reported_responses": 73,
  "reasoning_tokens_missing_responses": 0
}
```
