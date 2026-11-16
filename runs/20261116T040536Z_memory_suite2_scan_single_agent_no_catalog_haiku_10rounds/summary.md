# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1441

Best: round_07_8-blocks-per-sm-occupancy-probe+single-pass-decoupled-look-back+16-byte-vectorized-loads-and-stores+grow-only-scratch-buffer-reuse at 2.2729x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.878 | 1.0000x |
| 1 | round_01_single-pass-decoupled-look-back+16-byte-vectorized-loads-and-stores+warp-shuffle-scan-with-smem-exchange+packed-64-bit-tile-status-words | - | True | 3.165 | 1.8546x |
| 2 | round_02_grow-only-scratch-buffer-reuse+6-blocks-per-sm-launch-bounds+single-pass-decoupled-look-back+16-byte-vector-loads-and-stores | - | True | 2.586 | 2.2717x |
| 3 | round_03_larger-8192-element-tile-per-block+more-bytes-in-flight-per-thread+grow-only-scratch-buffer-reuse+single-pass-decoupled-look-back | - | True | 2.685 | 2.1866x |
| 4 | round_04_512-threads-8192-element-tile+no-register-spills-at-4-rows+single-pass-decoupled-look-back+grow-only-scratch-buffer-reuse | - | True | 2.735 | 2.1484x |
| 5 | round_05_streaming-loads-and-stores-ldcs-stcs+single-pass-decoupled-look-back+grow-only-scratch-buffer-reuse+6-blocks-per-sm-launch-bounds | - | True | 2.586 | 2.2717x |
| 6 | round_06_128-threads-2048-element-tile+12-resident-blocks-per-sm+single-pass-decoupled-look-back+vectorized-loads-and-stores | - | True | 2.587 | 2.2708x |
| 7 | round_07_8-blocks-per-sm-occupancy-probe+single-pass-decoupled-look-back+16-byte-vectorized-loads-and-stores+grow-only-scratch-buffer-reuse | - | True | 2.584 | 2.2729x |
| 8 | round_08_persistent-blocks-with-tile-ticket+prefetch-next-tile-during-look-back+16-byte-vectorized-loads-and-stores+packed-64-bit-look-back-status | - | True | 2.604 | 2.2578x |
| 9 | round_09_persistent-blocks-with-tile-ticket+prefetch-next-tile-during-look-back+no-register-spills-at-3-blocks+16-byte-vectorized-loads-and-stores | - | True | 2.595 | 2.2639x |
| 10 | round_10_streaming-loads-and-stores-ldcs-stcs+single-pass-decoupled-look-back+8-blocks-per-sm-occupancy+grow-only-scratch-buffer-reuse | - | True | 2.598 | 2.2612x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 483,
  "cost_usd": 0.1440811,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 568.7561058099964,
  "input_tokens": 1048416,
  "output_tokens": 78479,
  "reasoning_tokens": 28736,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
