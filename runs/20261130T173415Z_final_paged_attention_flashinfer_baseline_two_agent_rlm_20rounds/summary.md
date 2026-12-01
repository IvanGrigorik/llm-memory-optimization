# Optimization result

Benchmark: memory_paged_attention_flashinfer
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $3.8513

Best: round_19_batch-fastest-grid-order-per-sm-load-1-325-1-277+register-page-offsets-delete-the-shared-offset-rotation+l2-evict-first-on-the-streaming-kv-cp-async-loads at 1.0099x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 2.547 | 1.0000x |
| 1 | round_01_work-stealing-persistent-blocks-atomic-item-queue+device-side-launch-plan-no-per-launch-host-sync+finer-kv-chunks-to-shrink-the-end-of-kernel-tail | 0 | True | 2.573 | 0.9904x |
| 2 | round_02_missing-reuse+producer-consumer-conflicts+all-kv-heads-per-block-chunk-ownership-8x-less-kv-read | 1 | True | 2.594 | 0.9823x |
| 3 | round_03_zero-per-launch-host-overhead-device-plan-no-d2h-sync+keep-roofline-body-static-1-wave-grid-no-steal-loop | 0 | True | 2.582 | 0.9865x |
| 4 | round_04_per-block-plan-recompute-drop-the-plan-kernel+unfused-kernels-intermediate-round-trips-dram | 3 | True | 2.569 | 0.9916x |
| 5 | round_05_exact-one-wave-grid-8-blocks-sm-x-142-sms+two-launch-path-plan-folded-into-blocks-no-plan-kernel | 4 | True | 2.579 | 0.9880x |
| 6 | round_06_global-atomics-and-cross-block-exchange+single-launch-last-block-per-seq-kv-merges-partials+one-wave-grid-no-register-cap | 4 | True | 2.57 | 0.9911x |
| 7 | round_07_one-wave-grid-1136-without-register-cap-two-launch-path+zero-per-launch-host-overhead-device-plan-no-d2h-sync | 4 | True | 2.576 | 0.9889x |
| 8 | round_08_producer-consumer-conflicts+3-stage-cp-async-pipeline-21-in-flight-slots-per-sm+right-size-the-merge-kernel-s-pipeline | 4 | True | 2.563 | 0.9942x |
| 9 | round_09_single-launch-last-block-per-seq-kv-merges-partials+global-atomics-and-cross-block-exchange+skip-partial-round-trip-when-a-sequence-has-one-chunk | 8 | True | 2.606 | 0.9776x |
| 10 | round_10_lean-register-only-merge-kernel-no-cp-async-no-smem+no-partial-round-trip-for-single-chunk-sequences+producer-consumer-conflicts | 8 | True | 2.557 | 0.9962x |
| 11 | round_11_per-warp-plan-no-shared-publish-or-barrier+9-blocks-sm-with-2-stage-pipeline-and-finer-chunks+lean-register-only-merge-kernel-no-cp-async-no-smem | 10 | True | 2.578 | 0.9883x |
| 12 | round_12_uint32-page-offsets-for-a-9th-block-sm+round-0-geometry-2-stages-159-chunks-tail-ratio-1-24+lean-register-only-merge-kernel-no-cp-async-no-smem | 10 | True | 2.568 | 0.9920x |
| 13 | round_13_plan-free-3-d-grid-chunk-index-from-blockidx+partials-indexed-by-batch-chunk-kv-head+lean-register-only-merge-kernel-no-cp-async-no-smem | 10 | True | 2.559 | 0.9956x |
| 14 | round_14_2-stage-pipeline-uint32-offsets-for-9-10-blocks-sm+one-exact-resident-wave-of-plan-free-blocks+lean-register-only-merge-kernel-no-cp-async-no-smem | 13 | True | 2.542 | 1.0022x |
| 15 | round_15_one-warp-per-batch-kv-head-merge-task+unroll-the-partial-load-chain-by-4+lean-register-only-merge-kernel-no-cp-async-no-smem | 14 | True | 2.545 | 1.0012x |
| 16 | round_16_l2-evict-first-on-the-streaming-kv-cp-async-loads+l2-evict-last-on-the-partial-stores-so-the-merge-hits-l2+lean-register-only-merge-kernel-no-cp-async-no-smem | 14 | True | 2.534 | 1.0049x |
| 17 | round_17_halve-the-chunk-to-2048-tokens-tail-ratio-1-34-1-14+l2-evict-first-on-the-streaming-kv-cp-async-loads+l2-evict-last-on-the-partial-stores-so-the-merge-hits-l2 | 16 | True | 2.54 | 1.0030x |
| 18 | round_18_register-page-offsets-delete-the-shared-offset-rotation+l2-evict-first-on-the-streaming-kv-cp-async-loads+l2-evict-last-on-the-partial-stores-so-the-merge-hits-l2 | 16 | True | 2.531 | 1.0065x |
| 19 | round_19_batch-fastest-grid-order-per-sm-load-1-325-1-277+register-page-offsets-delete-the-shared-offset-rotation+l2-evict-first-on-the-streaming-kv-cp-async-loads | 18 | True | 2.523 | 1.0099x |
| 20 | round_20_11-blocks-sm-via-a-46-register-launch-bound+batch-fastest-grid-order-per-sm-load-1-325-1-277+register-page-offsets-delete-the-shared-offset-rotation | 19 | True | 2.535 | 1.0049x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 645,
  "gpu_invocations": 813,
  "cost_usd": 3.8512597619999975,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 14147.191101642995,
  "input_tokens": 34365186,
  "output_tokens": 1644461,
  "reasoning_tokens": 1407726,
  "reasoning_tokens_reported_responses": 645,
  "reasoning_tokens_missing_responses": 0
}
```
