# Optimization result

Benchmark: gemm_square_16k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1548

Best: round_09_b-tile-loads-issued-first+k-loop-unroll-for-static-stages+mma-sync-with-ldmatrix+2-stage-cp-async-wide-k-tile at 5.1840x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 395.4 | 1.0000x |
| 1 | round_01_mma-sync-tensor-core-fragments+cp-async-multistage-pipeline+ldmatrix-shared-memory-fragment-loads+grouped-block-rasterization-for-l2-reuse | - | True | 88.67 | 4.4841x |
| 2 | round_02_larger-128x256-block-tile+4-stage-cp-async-pipeline+mma-sync-with-ldmatrix+xor-swizzled-shared-memory | - | True | 81.03 | 4.9113x |
| 3 | round_03_non-volatile-mma-to-enable-scheduling+ldmatrix-fragment-loads+4-stage-cp-async-pipeline+larger-128x256-block-tile | - | True | 81.6 | 4.8716x |
| 4 | round_04_two-blocks-per-sm-for-latency-hiding+cp-async-3-stage-pipeline+ldmatrix-with-mma-sync+grouped-block-rasterization | - | True | 95.03 | 4.1819x |
| 5 | round_05_wider-k-tile-to-halve-barriers+2-stage-cp-async-pipeline+ldmatrix-with-mma-sync+grouped-block-rasterization | - | True | 78.56 | 5.0540x |
| 6 | round_06_mma-sync-tensor-core-fragments+2-stage-cp-async-wide-k-tile+ldmatrix-swizzled-shared-loads+grouped-rasterization-for-l2-reuse | - | True | 77.57 | 5.1047x |
| 7 | round_07_k-loop-unroll-for-static-stages+mma-sync-with-ldmatrix+2-stage-cp-async-wide-k-tile+grouped-rasterization-for-l2-reuse | - | True | 79.88 | 5.0067x |
| 8 | round_08_k-loop-unroll-for-static-stages+mma-sync-with-ldmatrix+2-stage-cp-async-wide-k-tile+grouped-rasterization-for-l2-reuse | - | True | 76.89 | 5.1703x |
| 9 | round_09_b-tile-loads-issued-first+k-loop-unroll-for-static-stages+mma-sync-with-ldmatrix+2-stage-cp-async-wide-k-tile | - | True | 76.5 | 5.1840x |
| 10 | round_10_cp-async-issued-mid-compute+k-loop-unroll-for-static-stages+mma-sync-with-ldmatrix+2-stage-cp-async-wide-k-tile | - | True | 77.42 | 5.1185x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 322,
  "cost_usd": 0.1548139,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1829.7338930650003,
  "input_tokens": 1082544,
  "output_tokens": 93119,
  "reasoning_tokens": 43975,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
