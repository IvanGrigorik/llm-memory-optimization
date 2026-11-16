# Optimization result

Benchmark: gemm_wide_k256
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1810

Best: round_02_square-128x128-tile-cuts-l2-reads+3-stage-cp-async-pipeline+mma-sync-ldmatrix-swizzled-shared+vectorized-streaming-stores at 3.0454x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 19.39 | 1.0000x |
| 1 | round_01_mma-sync-ldmatrix-trans+cp-async-double-buffered-pipeline+xor-swizzled-shared-layout+vectorized-direct-streaming-stores | - | True | 8.828 | 2.1102x |
| 2 | round_02_square-128x128-tile-cuts-l2-reads+3-stage-cp-async-pipeline+mma-sync-ldmatrix-swizzled-shared+vectorized-streaming-stores | - | True | 6.118 | 3.0454x |
| 3 | round_03_single-barrier-per-k-chunk+16-warp-512-thread-block-2-blocks-sm+3-stage-cp-async-prefetch+mma-sync-swizzled-ldmatrix | - | True | 8.593 | 2.1965x |
| 4 | round_04_single-barrier-per-k-chunk+8-warp-64x32-tile-min-shared-loads+3-stage-cp-async-prefetch+mma-sync-swizzled-ldmatrix | - | True | 8.168 | 2.3109x |
| 5 | round_05_bk-64-4-barriers-per-block+1-deep-cp-async-prefetch+8-chunk-xor-swizzle-for-both-operands+mma-sync-ldmatrix | - | True | 6.903 | 2.6988x |
| 6 | round_06_1024-thread-block-66-occupancy+bk-64-4-barriers-per-block+8-chunk-xor-swizzle-zero-conflicts+mma-sync-ldmatrix | - | True | 8.165 | 2.3402x |
| 7 | round_07_3-stage-cp-async-2-deep-prefetch+bk-64-4-barriers-per-block+8-chunk-xor-swizzle-zero-conflicts+mma-sync-ldmatrix | - | True | 8.28 | 2.3103x |
| 8 | round_08_256x128-tile-25-less-l2-read-traffic+bk-64-4-barriers-per-block+8-chunk-xor-swizzle-zero-conflicts+mma-sync-ldmatrix | - | True | 7.395 | 2.5868x |
| 9 | round_09_3-stage-cp-async-2-deep-prefetch+1024-threads-66-occupancy+bk-64-4-barriers-per-block+8-chunk-xor-swizzle | - | True | 7.982 | 2.3967x |
| 10 | round_10_128x128-tile-16-warps-of-32x32+bk-64-4-k-chunks-4-barriers+3-stage-cp-async-2-deep-prefetch+8-chunk-xor-swizzle-zero-conflicts | - | True | 8.265 | 2.2841x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 332,
  "cost_usd": 0.18095778399999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1372.4874467429981,
  "input_tokens": 1371923,
  "output_tokens": 158195,
  "reasoning_tokens": 117217,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
