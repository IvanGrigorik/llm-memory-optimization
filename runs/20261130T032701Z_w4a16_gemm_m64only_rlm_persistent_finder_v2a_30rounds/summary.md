# Optimization result

Benchmark: memory_w4a16_gemm_m64
Status: running
Reason: Original validated and measured
Mode: profiler_guided
Estimated model cost: $3.4205

Best: round_26_offset-free-int4-dequant-row-sum-correction+dequant-alu-reduction-drop-sub-f16x2 at 117.3307x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.475 | 1.0000x |
| 1 | round_01_unvectorized-loads+uncoalesced-access+missing-reuse+exposed-load-latency-synchronous-loads+k-major-weight-repack-per-128-fp32-group-scaling | 0 | True | 0.2079 | 25.9215x |
| 2 | round_02_tensor-core-m16n8k16-dequant-gemm-nibble-pair-layout+cp-async-double-buffered-x-staging+warp-tile-32-rows-x-16-cols-with-a-b-fragment-reuse+balanced-single-wave-grid-138-blocks-x-10-warps | 1 | True | 0.1014 | 49.8974x |
| 3 | round_03_20-warp-block-one-16x16-tile-per-warp+weight-load-software-pipeline-4-k-steps-of-lookahead+unvectorized-loads+exposed-load-latency-synchronous-loads | 2 | True | 0.07635 | 66.1743x |
| 4 | round_04_shared-staged-weights-via-cp-async-no-per-warp-ldg+8-column-tile-contiguous-weight-layout-100-sector-use+producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 3 | True | 0.05427 | 99.3558x |
| 5 | round_05_two-m-tiles-per-warp-dequant-amortized-over-32-mma+16-byte-weight-loads-uint4-per-k-step-pair+deeper-weight-pipeline-4-stages+unvectorized-loads | 4 | True | 0.0552 | 97.9652x |
| 6 | round_06_two-5-warp-blocks-per-sm-independent-cp-async-pipelines+producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 5 | True | 0.05947 | 84.9903x |
| 7 | round_07_20-warps-sm-8-column-warps+one-cp-async-per-thread-for-weights+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 5 | True | 0.0553 | 97.6759x |
| 8 | round_08_fewer-barriers-x-staged-in-256-k-units-3-stages+dequant-ilp-batching-over-4-k-steps+warp-private-weight-pipeline-no-barrier-for-weights+producer-consumer-conflicts | 5 | True | 0.05325 | 98.6163x |
| 9 | round_09_pointer-increment-addressing-hoisted-invariants+chunk-loop-unrolled-by-2-static-stage-parity+static-4-step-x-copy-schedule-no-copy-loop+split-accumulators-for-hmma-chain-ilp | 8 | True | 0.05118 | 104.5627x |
| 10 | round_10_split-k-two-blocks-per-sm-k-halved-20-warps-sm+half2-atomic-split-k-combine+two-weight-stages-to-fit-two-blocks-per-sm+producer-consumer-conflicts | 9 | True | 0.05062 | 106.7408x |
| 11 | round_11_two-deep-software-pipeline-of-dequant-vs-mma+a-fragment-ldsm-prefetch-one-batch-ahead+exposed-load-latency-synchronous-loads | 10 | True | 0.05051 | 106.6560x |
| 12 | round_12_a-fragment-double-buffer-each-ldsm-issued-once+peeled-loop-tail-no-copy-predicates-in-the-hot-loop+uniform-address-copy-path-no-per-iteration-64-bit-math | 11 | True | 0.05051 | 106.5613x |
| 13 | round_13_20-warps-sm-via-8-column-warp-tiles+warp-per-weight-tile-staging-one-cp-async-per-thread+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 11 | True | 0.04813 | 112.7660x |
| 14 | round_14_16-column-warps-2-row-groups-x-10-col-groups+block-shared-weight-staging-20-slots+producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 13 | True | 0.0471 | 114.1946x |
| 15 | round_15_explicit-register-dataflow-no-dynamically-indexed-buffers+macro-expanded-sub-batch-body-each-ldsm-emitted-once+producer-consumer-conflicts | 14 | True | 0.0471 | 114.5007x |
| 16 | round_16_dequant-one-sub-batch-ahead-interleaved-with-mma+pair-loop-unrolled-2x-with-literal-stage-indices+producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 15 | True | 0.0471 | 114.8043x |
| 17 | round_17_weight-prefetch-two-pairs-ahead-6-stages+split-commit-groups-with-cp-wait-1+producer-consumer-conflicts | 16 | True | 0.04912 | 110.0612x |
| 18 | round_18_half-sub-batch-alu-mma-interleave+producer-consumer-conflicts | 16 | True | 0.0471 | 114.3261x |
| 19 | round_19_per-warp-staggered-copy-issue-de-burst-dram+producer-consumer-conflicts | 18 | True | 0.048 | 112.2560x |
| 20 | round_20_a-fragment-pipeline-2-steps-of-lookahead-4-sets+exposed-load-latency-synchronous-loads | 16 | True | 0.0471 | 114.6848x |
| 21 | round_21_weight-word-prefetch-2-sub-batches-ahead+exposed-load-latency-synchronous-loads | 20 | True | 0.0471 | 107.6298x |
| 22 | round_22_missing-reuse+l2-persistence-window-for-packed-weights | 16 | True | 0.04608 | 109.8333x |
| 23 | round_23_scales-staged-in-shared-memory-via-cp-async+exposed-load-latency-synchronous-loads | 22 | True | 0.04608 | 116.9889x |
| 24 | round_24_l2-prefetch-stage-4-pairs-ahead-of-the-cp-async+producer-consumer-conflicts | 23 | True | 0.05222 | 99.1275x |
| 25 | round_25_pointer-increment-stage-offsets-and-stream-pointers+dead-host-side-l2-window-removal | 23 | True | 0.04678 | 115.4036x |
| 26 | round_26_offset-free-int4-dequant-row-sum-correction+dequant-alu-reduction-drop-sub-f16x2 | 23 | True | 0.04602 | 117.3307x |
| 27 | round_27_last-pair-peeled-out-of-the-loop-no-in-loop-copy-guard+scale-conversion-hoisted-off-the-dependency-chain | 26 | True | 0.04581 | 116.8687x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 480,
  "gpu_invocations": 481,
  "cost_usd": 3.4204598959999974,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 15910.496122102006,
  "input_tokens": 27652138,
  "output_tokens": 2416838,
  "reasoning_tokens": 2113104,
  "reasoning_tokens_reported_responses": 478,
  "reasoning_tokens_missing_responses": 0
}
```
