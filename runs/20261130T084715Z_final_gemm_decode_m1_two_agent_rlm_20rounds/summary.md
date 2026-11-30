# Optimization result

Benchmark: gemm_decode_m1
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $1.2224

Best: round_15_fully-unrolled-k-loop-straight-line-512-load-body+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b+streaming-c-stores-stcs-to-skip-l2-write-allocate at 1.5427x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.7813 | 1.0000x |
| 1 | round_01_bank-conflicts+exposed-load-latency-synchronous-loads+split-k-partial-reduction-for-m-1-decode+missing-reuse+producer-consumer-conflicts | 0 | True | 0.5418 | 1.4488x |
| 2 | round_02_unvectorized-loads+wide-contiguous-dram-reads-8-kb-per-k-row+deeper-per-thread-mlp-8-loads-in-flight+cross-block-split-k-with-separate-fp32-reduce-kernel | 1 | True | 0.5435 | 1.4365x |
| 3 | round_03_zero-partial-in-block-split-k-epilogue+unvectorized-loads+streaming-evict-first-loads-ldcs-for-read-once-b+deeper-per-thread-mlp-8-loads-in-flight | 2 | True | 0.5316 | 1.4695x |
| 4 | round_04_occupancy-raise-512-threads-2-blocks-sm+prologue-overlap-prefetch-b-before-the-a-barrier+streaming-evict-first-loads-ldcs-for-read-once-b | 3 | True | 0.5315 | 1.4753x |
| 5 | round_05_one-balanced-wave-112-equal-blocks-no-tail-imbalance+512-b-contiguous-run-per-warp-load-nslot-32+streaming-evict-first-loads-ldcs-for-read-once-b+prologue-overlap-prefetch-b-before-the-a-barrier | 4 | True | 0.532 | 1.5349x |
| 6 | round_06_deeper-per-thread-mlp-16-loads-in-flight+streaming-evict-first-loads-ldcs-for-read-once-b+prologue-overlap-prefetch-b-before-the-a-barrier+one-balanced-wave-112-equal-blocks-no-tail-imbalance | 5 | True | 0.5309 | 1.4776x |
| 7 | round_07_vectorized-a-broadcast-one-lds-128-per-8-16-k-rows+consecutive-k-row-mapping-per-thread+streaming-evict-first-loads-ldcs-for-read-once-b+deeper-per-thread-mlp-16-loads-in-flight+one-balanced-wave-112-equal-blocks-no-tail-imbalance | 6 | True | 0.5313 | 1.4762x |
| 8 | round_08_1024-thread-block-32-warps-sm-same-in-flight-bytes+vectorized-a-broadcast-one-lds-128-per-8-16-k-rows+two-phase-shared-memory-split-k-fold-no-dram-partials+streaming-evict-first-loads-ldcs-for-read-once-b | 7 | True | 0.5324 | 1.4735x |
| 9 | round_09_software-pipelined-double-buffered-k-loop+vectorized-a-broadcast-one-lds-128-per-8-16-k-rows+streaming-evict-first-loads-ldcs-for-read-once-b+one-balanced-wave-112-equal-blocks-no-tail-imbalance | 7 | True | 0.5314 | 1.4748x |
| 10 | round_10_no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-c-stores-stcs-to-skip-l2-write-allocate+streaming-evict-first-loads-ldcs-for-read-once-b+one-balanced-wave-112-equal-blocks-no-tail-imbalance | 7 | True | 0.5305 | 1.4767x |
| 11 | round_11_4x-longer-dram-row-runs-2-kb-per-row-via-bn-1024+cross-block-split-k-4-with-tiny-fp32-reduce-kernel+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b | 10 | True | 0.5335 | 1.4673x |
| 12 | round_12_two-blocks-per-sm-epilogues-overlap-other-blocks-loads+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b+single-barrier-in-block-split-k-epilogue | 10 | True | 0.5314 | 1.4743x |
| 13 | round_13_barrier-free-warp-shuffle-split-k-epilogue+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b+streaming-c-stores-stcs-to-skip-l2-write-allocate | 10 | True | 1.679 | 0.4657x |
| 14 | round_14_full-depth-in-flight-loads-unroll-32-128-regs+warp-contiguous-512-b-loads-one-k-row-per-warp+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b | 10 | True | 0.531 | 1.4744x |
| 15 | round_15_fully-unrolled-k-loop-straight-line-512-load-body+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b+streaming-c-stores-stcs-to-skip-l2-write-allocate | 10 | True | 0.5315 | 1.5427x |
| 16 | round_16_per-block-k-chunk-rotation-to-spread-dram-row-streams+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b+streaming-c-stores-stcs-to-skip-l2-write-allocate | 10 | True | 0.5335 | 1.4693x |
| 17 | round_17_single-barrier-epilogue-drop-redundant-barrier+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-evict-first-loads-ldcs-for-read-once-b+streaming-c-stores-stcs-to-skip-l2-write-allocate | 10 | True | 0.5304 | 1.4759x |
| 18 | round_18_last-use-cache-policy-for-read-once-b-ldlu+single-barrier-epilogue-drop-redundant-barrier+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-c-stores-stcs-to-skip-l2-write-allocate | 17 | True | 0.5304 | 1.4749x |
| 19 | round_19_a-vector-prefetch-one-iteration-ahead+last-use-cache-policy-for-read-once-b-ldlu+single-barrier-epilogue-drop-redundant-barrier+no-staging-a-broadcast-from-l1-removes-prologue-barrier+streaming-c-stores-stcs-to-skip-l2-write-allocate | 18 | True | 0.5302 | 1.4791x |
| 20 | round_20_unvectorized-loads+uncoalesced-access+exposed-load-latency-synchronous-loads+bank-conflicts+streaming-evict-first-loads-ldlu-for-read-once-b+one-balanced-wave-112-equal-blocks-no-tail-imbalance | 19 | True | 0.5303 | 1.4755x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 219,
  "gpu_invocations": 499,
  "cost_usd": 1.2224495499999994,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4377.601294513006,
  "input_tokens": 10763471,
  "output_tokens": 570168,
  "reasoning_tokens": 432952,
  "reasoning_tokens_reported_responses": 219,
  "reasoning_tokens_missing_responses": 0
}
```
