# Optimization result

Benchmark: rodinia_hotspot3d
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1395

Best: round_07_two-column-16-outputs-per-thread+single-wave-64x8-tile+cross-column-seam-shuffles+grouped-software-prefetch at 1.1250x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.009216 | 1.0000x |
| 1 | round_01_shared-memory-tiling+float4-vectorized-global-loads+z-plane-register-rolling+single-wave-launch-bounds | - | True | 0.009216 | 0.9740x |
| 2 | round_02_32x8-shared-tile+full-occupancy-6-blocks-sm+float4-vectorized-staging+z-plane-register-rolling | - | True | 0.01024 | 0.8766x |
| 3 | round_03_warp-shuffle-w-e-neighbors+register-resident-z-column+l1-cached-n-s-reuse+l2-only-power-loads | - | True | 0.009216 | 1.0000x |
| 4 | round_04_grouped-software-prefetch+warp-shuffle-w-e-neighbors+l1-cached-input-reuse+l2-only-streaming-stores | - | True | 0.008352 | 1.0824x |
| 5 | round_05_normal-l1-cached-input-loads+restrict-pointers-for-scheduling+grouped-software-prefetch+l2-only-streaming-stores | - | True | 0.00848 | 1.0717x |
| 6 | round_06_32x16-taller-tile+warp-shuffle-w-e-neighbors+grouped-software-prefetch+l2-only-streaming-stores | - | True | 0.008192 | 1.1211x |
| 7 | round_07_two-column-16-outputs-per-thread+single-wave-64x8-tile+cross-column-seam-shuffles+grouped-software-prefetch | - | True | 0.008192 | 1.1250x |
| 8 | round_08_z-pipelined-shared-memory+cp-async-async-staging+single-wave-32x16-tile+aligned-shared-buffers | - | True | 0.009184 | 1.0035x |
| 9 | round_09_full-8-plane-n-s-prefetch+two-column-16-outputs-per-thread+cross-column-seam-shuffles+l2-only-streaming-stores | - | True | 0.009216 | 0.9948x |
| 10 | round_10_float2-vectorized-pair-per-thread+two-seam-shuffles-per-plane+grouped-software-prefetch+l2-only-vector-stores | - | True | 0.008896 | 1.0180x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 354,
  "cost_usd": 0.139521522,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 991.0859859379707,
  "input_tokens": 1029081,
  "output_tokens": 131536,
  "reasoning_tokens": 112784,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
