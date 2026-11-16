# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2167

Best: round_07_loop-unroll-for-static-stage-indices+bk-64-two-stage-cp-async-pipeline+128x256-tile-with-64x64-warps+split-k-last-block-reduction at 14.6575x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 38.96 | 1.0000x |
| 1 | round_01_tensor-core-mma-sync-tiling+cp-async-multi-stage-pipeline+ldmatrix-with-swizzled-shared-memory+split-k-with-last-block-reduction | - | True | 6.189 | 6.2784x |
| 2 | round_02_128x256-tile-with-64x64-warps+4-stage-cp-async-pipeline+ldmatrix-with-swizzled-smem+split-k-last-block-reduction | - | True | 4.839 | 8.0323x |
| 3 | round_03_stream-k-balanced-work-split+128x256-tile-64x64-warp-tiles+4-stage-cp-async-pipeline+last-contributor-partial-reduction | - | True | 7.876 | 4.9512x |
| 4 | round_04_bk-64-two-stage-cp-async-pipeline+128x256-tile-with-64x64-warps+swizzled-ldmatrix-fragments+split-k-last-block-reduction | - | True | 4.477 | 8.6794x |
| 5 | round_05_hybrid-split-uses-all-142-sms+2-stage-bk-64-cp-async-pipeline+swizzled-ldmatrix-and-mma-sync+last-contributor-partial-reduction | - | True | 4.825 | 8.0542x |
| 6 | round_06_2-ctas-sm-for-barrier-overlap+128x128-tile-64x64-warps+3-stage-bk-32-cp-async-pipeline+last-arriving-split-reduction | - | True | 5.757 | 6.7488x |
| 7 | round_07_loop-unroll-for-static-stage-indices+bk-64-two-stage-cp-async-pipeline+128x256-tile-with-64x64-warps+split-k-last-block-reduction | - | True | 2.655 | 14.6575x |
| 8 | round_08_4-stage-bk-32-cp-async-pipeline+static-stage-indices-unroll-by-4+128x256-tile-with-64x64-warps+split-k-last-block-reduction | - | True | 4.914 | 7.9077x |
| 9 | round_09_mma-sync-tensor-cores-with-ldmatrix+bk-64-two-stage-cp-async-pipeline+static-stage-indices-loop-unroll-by-two+split-k-with-last-block-reduction | - | True | 2.68 | 14.5057x |
| 10 | round_10_mma-sync-tensor-cores-with-ldmatrix+bk-64-two-stage-cp-async-pipeline+static-stage-indices-loop-unroll-by-two+split-k-with-last-block-reduction | - | True | 2.727 | 14.2782x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 322,
  "cost_usd": 0.21667739999999996,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 833.5063999830018,
  "input_tokens": 1474849,
  "output_tokens": 138385,
  "reasoning_tokens": 82558,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
