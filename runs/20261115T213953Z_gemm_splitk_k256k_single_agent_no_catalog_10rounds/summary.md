# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2759

Best: round_10_a-fragment-software-pipelining+double-wide-a-tile-128b-rows+128x256-tile-cuts-l2-traffic+split-k-atomics-epilogue at 7.8999x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 39.22 | 1.0000x |
| 1 | round_01_multi-stage-cp-async-pipeline+128x128-tiling-with-2-way-split-k+conflict-free-padded-shared-layout+warp-level-wmma-register-blocking | - | True | 6.115 | 6.3511x |
| 2 | round_02_single-launch-split-k-last-block-reduce+multi-stage-cp-async-pipeline+conflict-free-padded-shared-layout+coalesced-float4-stores | - | True | 6.205 | 6.2682x |
| 3 | round_03_64x64-warp-tile-4-warps+4-stage-cp-async-pipeline+single-launch-split-k-last-block-reduce+conflict-free-padded-shared-layout | - | True | 5.911 | 6.5832x |
| 4 | round_04_two-ctas-per-sm-for-8-warps+64x64-warp-tile+split-k-4-with-last-block-reduce+interleaved-ldmatrix-and-mma | - | True | 6.23 | 6.2397x |
| 5 | round_05_128x256-tile-to-cut-l2-traffic+64x64-warp-tile-with-8-warps+split-k-4-last-block-reduce+3-stage-cp-async-pipeline | - | True | 5.434 | 7.1494x |
| 6 | round_06_16-warps-via-512-threads+128x256-tile-to-cut-l2-traffic+split-k-4-last-block-reduce+3-stage-cp-async-pipeline | - | True | 5.634 | 6.9046x |
| 7 | round_07_split-k-atomics-epilogue+128x256-tile-to-cut-l2-traffic+64x64-warp-tile-with-8-warps+3-stage-cp-async-pipeline | - | True | 5.334 | 7.2923x |
| 8 | round_08_stream-k-work-partitioning+one-block-per-sm+split-k-atomics-epilogue+3-stage-cp-async-pipeline | - | True | 6.572 | 5.9188x |
| 9 | round_09_double-wide-a-tile-128b-rows+128x256-tile-cuts-l2-traffic+64x64-warp-tile-8-warps+split-k-atomics-epilogue | - | True | 4.971 | 7.8191x |
| 10 | round_10_a-fragment-software-pipelining+double-wide-a-tile-128b-rows+128x256-tile-cuts-l2-traffic+split-k-atomics-epilogue | - | True | 4.922 | 7.8999x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 322,
  "cost_usd": 0.27589459800000005,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1723.1586473749994,
  "input_tokens": 2129325,
  "output_tokens": 228642,
  "reasoning_tokens": 184216,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
