# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1920

Best: round_07_smaller-128-thread-blocks+streaming-cache-hint-for-weights+shared-memory-activation-staging at 19.1777x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.25 | 1.0000x |
| 1 | round_01_coalesced-16-byte-weight-loads+shared-memory-activation-staging+double-buffered-k-chunk-pipeline+magic-bit-nibble-conversion | - | True | 0.566 | 17.9250x |
| 2 | round_02_occupancy-via-register-cap+coalesced-16-byte-weight-loads+double-buffered-k-chunk-pipeline | - | True | 0.5652 | 18.1727x |
| 3 | round_03_software-prefetch-of-next-chunk-weights+occupancy-via-register-cap+shared-memory-activation-staging | - | True | 0.5626 | 18.0815x |
| 4 | round_04_conflict-free-shared-memory-staging+coalesced-16-byte-weight-loads+occupancy-via-register-cap | - | True | 0.5652 | 18.2751x |
| 5 | round_05_streaming-cache-hint-for-weights+shared-memory-activation-staging+occupancy-via-register-cap | - | True | 0.5448 | 18.9579x |
| 6 | round_06_streaming-hints-for-weights-and-scales+shared-memory-activation-staging+occupancy-via-register-cap | - | True | 0.5632 | 18.1155x |
| 7 | round_07_smaller-128-thread-blocks+streaming-cache-hint-for-weights+shared-memory-activation-staging | - | True | 0.5407 | 19.1777x |
| 8 | round_08_64-thread-blocks-for-finer-granularity+streaming-cache-hint-for-weights+shared-memory-activation-staging | - | True | 0.6134 | 16.7471x |
| 9 | round_09_prefetch-next-chunk-weights+smaller-128-thread-blocks+streaming-weight-loads | - | True | 0.554 | 18.4306x |
| 10 | round_10_128-thread-blocks-4-columns-per-warp+streaming-weight-loads+shared-memory-activation-staging | - | True | 0.5407 | 18.8986x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 18,
  "gpu_invocations": 452,
  "cost_usd": 0.19202950000000005,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 600.1866681549873,
  "input_tokens": 1469850,
  "output_tokens": 90089,
  "reasoning_tokens": 47670,
  "reasoning_tokens_reported_responses": 18,
  "reasoning_tokens_missing_responses": 0
}
```
