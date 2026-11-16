# Optimization result

Benchmark: gemm_decode_m32
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1449

Best: round_08_evict-first-l2-policy-on-b+xor-swizzled-a-tile+3-stage-cp-async-pipeline+3-blocks-per-sm at 1.6010x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.8601 | 1.0000x |
| 1 | round_01_cp-async-multi-stage-pipeline+mma-sync-tensor-cores-with-ldmatrix+padded-smem-to-avoid-bank-conflicts+16-byte-vectorized-global-loads | - | True | 0.5478 | 1.4935x |
| 2 | round_02_256b-wide-b-row-segments+cp-async-4-stage-pipeline+mma-sync-with-ldmatrix+conflict-free-padded-smem | - | True | 0.5404 | 1.5138x |
| 3 | round_03_l2-256b-prefetch-hint-on-b-loads+4-stage-cp-async-pipeline+mma-sync-with-ldmatrix | - | True | 0.54 | 1.5077x |
| 4 | round_04_4-warps-with-32-columns-each+4-stage-cp-async-pipeline+mma-sync-with-ldmatrix | - | True | 0.5396 | 1.5141x |
| 5 | round_05_64-column-tiles-for-finer-balance+3-blocks-per-sm-occupancy+4-stage-cp-async-pipeline+mma-sync-with-ldmatrix | - | True | 0.5742 | 1.4267x |
| 6 | round_06_evict-first-l2-policy-for-streamed-b+4-stage-cp-async-pipeline+4-warps-with-32-columns-each+mma-sync-with-ldmatrix | - | True | 0.5393 | 1.5115x |
| 7 | round_07_xor-swizzled-a-tile+3-stage-cp-async-pipeline+3-blocks-per-sm+4-warps-with-32-columns | - | True | 0.5384 | 1.5990x |
| 8 | round_08_evict-first-l2-policy-on-b+xor-swizzled-a-tile+3-stage-cp-async-pipeline+3-blocks-per-sm | - | True | 0.5385 | 1.6010x |
| 9 | round_09_evict-last-l2-policy-on-a+evict-first-l2-policy-on-b+xor-swizzled-a-tile+3-stage-cp-async-pipeline | - | True | 0.5386 | 1.5959x |
| 10 | round_10_streaming-st-global-cs-epilogue-stores+evict-first-l2-policy-on-b+xor-swizzled-a-tile+3-stage-cp-async-pipeline | - | True | 0.5376 | 1.5150x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 17,
  "gpu_invocations": 322,
  "cost_usd": 0.14485140000000005,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 387.6122341519949,
  "input_tokens": 1075074,
  "output_tokens": 74688,
  "reasoning_tokens": 26327,
  "reasoning_tokens_reported_responses": 17,
  "reasoning_tokens_missing_responses": 0
}
```
