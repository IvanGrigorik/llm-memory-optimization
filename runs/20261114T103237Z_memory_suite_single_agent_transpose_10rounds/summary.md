# Optimization result

Benchmark: memory_transpose
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1310

Best: round_10_uncoalesced-access+missing-reuse+unvectorized-loads at 2.2722x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 1.47 | 1.0000x |
| 1 | round_01_uncoalesced-access+unvectorized-loads+missing-reuse | - | True | 0.6748 | 2.1792x |
| 2 | round_02_uncoalesced-access+unvectorized-loads+missing-reuse | - | True | 0.6789 | 2.1659x |
| 3 | round_03_uncoalesced-access+unvectorized-loads+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 0.7116 | 2.0664x |
| 4 | round_04_uncoalesced-access+unvectorized-loads+missing-reuse | - | True | 0.6766 | 2.1732x |
| 5 | round_05_bank-conflicts+unvectorized-loads+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.6747 | 2.1795x |
| 6 | round_06_exposed-load-latency-synchronous-loads+bank-conflicts+producer-consumer-conflicts+unvectorized-loads | - | True | 0.6769 | 2.1724x |
| 7 | round_07_exposed-load-latency-synchronous-loads+bank-conflicts+unvectorized-loads+uncoalesced-access | - | True | 0.6758 | 2.1758x |
| 8 | round_08_uncoalesced-access+bank-conflicts | - | True | 0.6607 | 2.2257x |
| 9 | round_09_uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 0.6564 | 2.2402x |
| 10 | round_10_uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 0.6472 | 2.2722x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 464,
  "cost_usd": 0.130972688,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 962.540602724941,
  "input_tokens": 1038373,
  "output_tokens": 99361,
  "reasoning_tokens": 78081,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
