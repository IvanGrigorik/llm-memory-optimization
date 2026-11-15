# Optimization result

Benchmark: memory_histogram
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.0730

Best: round_10_shared-mem-privatized-histogram+per-warp-replication+streaming-int4-loads+multi-wave-grid at 30.3303x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 9.196 | 1.0000x |
| 1 | round_01_shared-mem-privatized-histogram+per-warp-replication+vectorized-int4-loads+multi-pass-bin-partitioning | - | True | 0.3063 | 30.0178x |
| 2 | round_02_unroll-2-for-more-mlp+streaming-ldcs-loads+shared-mem-privatized-histogram+per-warp-replication | - | True | 0.3062 | 30.0334x |
| 3 | round_03_multi-wave-grid-to-hide-drain+streaming-ldcs-loads+shared-mem-privatized-histogram+per-warp-replication | - | True | 0.3052 | 30.2220x |
| 4 | round_04_8-wave-grid-to-shrink-drain-tail+streaming-ldcs-loads+shared-mem-privatized-histogram+per-warp-replication | - | True | 0.3052 | 30.1342x |
| 5 | round_05_512-thread-blocks-16-replicas+streaming-ldcs-loads+shared-mem-privatized-histogram+multi-wave-grid | - | True | 0.3058 | 30.0688x |
| 6 | round_06_unroll-4-independent-loads+barrier-only-when-replicas-shared+streaming-ldcs-loads+shared-mem-privatized-histogram | - | True | 0.3052 | 30.1343x |
| 7 | round_07_unroll-2-independent-loads+no-host-device-query-in-launch+conditional-startup-barrier+shared-mem-privatized-histogram | - | True | 0.3053 | 30.1153x |
| 8 | round_08_16-wave-fine-grained-grid+streaming-ldcs-loads+shared-mem-privatized-histogram+per-warp-replication | - | True | 0.3052 | 30.1342x |
| 9 | round_09_4-replicas-to-halve-per-block-overhead+4-wave-grid+streaming-ldcs-loads+shared-mem-privatized-histogram | - | True | 0.3052 | 30.1263x |
| 10 | round_10_shared-mem-privatized-histogram+per-warp-replication+streaming-int4-loads+multi-wave-grid | - | True | 0.3053 | 30.3303x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 13,
  "gpu_invocations": 452,
  "cost_usd": 0.073024406,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 832.5408198588993,
  "input_tokens": 576109,
  "output_tokens": 56346,
  "reasoning_tokens": 32778,
  "reasoning_tokens_reported_responses": 13,
  "reasoning_tokens_missing_responses": 0
}
```
