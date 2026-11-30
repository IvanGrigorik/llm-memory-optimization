# Optimization result

Benchmark: memory_w4a16_gemm_m64
Status: complete
Reason: Completed all 30 optimization rounds
Mode: profiler_guided
Estimated model cost: $1.5874

Best: round_23_lds-64-single-vector-weight-fragment+rz-c-first-mma-no-accg-clear+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+lop3-prmt-dequant-5-ops at 114.4122x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.111 | 1.0000x |
| 1 | round_01_weights-repacked-to-mma-fragment-order-custom+cp-async-multi-stage-pipeline+shared-memory-tiling-with-reuse+tensor-core-mma-m16n8k16-with-m-64-tile+in-register-int4-dequant-prmt-magic-constant+bank-conflict-free-ldmatrix-padding | - | False | - | - |
| 2 | round_02_scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights+cp-async-7-stage-pipeline+mma-m16n8k16-m-64-tile+in-register-prmt-int4-dequant | - | True | 0.06349 | 86.0164x |
| 3 | round_03_2-blocks-sm-for-latency-hiding+hoisted-cp-async-descriptors+unrolled-k-tile-loop-b-preloaded+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.06744 | 80.9673x |
| 4 | round_04_10-warps-sm-via-per-warp-column-group+warp-private-weight-staging+hoisted-cp-async-descriptors+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.05325 | 102.7788x |
| 5 | round_05_m-split-to-double-resident-warps+10-stage-cp-async-pipeline+warp-private-weight-staging+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.07373 | 69.0143x |
| 6 | round_06_overhead-free-hoisted-inner-loop+128-wide-k-stage-half-the-barriers+warp-private-weight-staging+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | False | - | - |
| 7 | round_07_overhead-free-hoisted-inner-loop+128-wide-k-stage-half-the-barriers+warp-private-weight-staging+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.05018 | 109.2079x |
| 8 | round_08_paired-m-split-blocks-on-one-sm+2-blocks-sm-for-latency-hiding+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.05632 | 96.6170x |
| 9 | round_09_lop3-prmt-dequant-5-ops+balanced-a-staging-across-warps+division-free-scale-staging+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.05018 | 108.6250x |
| 10 | round_10_weights-stream-global-registers-no-smem+coalesced-ldg-128-weight-fragment+5-stage-cp-async-x-pipeline+scale-folded-in-fp32-accum-domain+lop3-prmt-dequant-5-ops | - | True | 0.08192 | 62.3125x |
| 11 | round_11_paired-m-split-deep-5-stage-pipeline+2-blocks-sm-for-latency-hiding+rz-c-first-mma-no-accg-clear+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.06298 | 85.8110x |
| 12 | round_12_in-block-m-split-20-warps-sm+rz-c-first-mma-no-accg-clear+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.05222 | 103.8045x |
| 13 | round_13_doubled-column-tile-half-the-x-traffic+warp-private-weight-staging+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.0553 | 97.7870x |
| 14 | round_14_8-stage-cp-async-pipeline-deep-mlp+warp-private-weight-staging+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain+fragment-ordered-int4-weights | - | True | 0.0501 | 108.1878x |
| 15 | round_15_cp-async-scale-staging-no-blocking-prologue+8-stage-cp-async-pipeline-deep-mlp+warp-private-weight-staging+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.04915 | 110.1924x |
| 16 | round_16_in-block-m-split-20-warps-sm+8-stage-cp-async-pipeline-deep-mlp+cp-async-scale-staging-no-blocking-prologue+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.05427 | 101.4528x |
| 17 | round_17_fewer-longer-weight-streams-160-cols+cp-async-scale-staging-no-blocking-prologue+6-stage-cp-async-pipeline+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.0655 | 84.1204x |
| 18 | round_18_half2-epilogue-stores+l1-cached-x-staging-ca+8-stage-cp-async-pipeline-deep-mlp+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.05632 | 98.1182x |
| 19 | round_19_half2-epilogue-stores+8-stage-cp-async-pipeline-deep-mlp+cp-async-scale-staging-no-blocking-prologue+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.04915 | 112.1488x |
| 20 | round_20_sequential-per-block-weight-stream+half2-epilogue-stores+8-stage-cp-async-pipeline-deep-mlp+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | False | - | - |
| 21 | round_21_sequential-per-block-weight-stream+half2-epilogue-stores+8-stage-cp-async-pipeline-deep-mlp+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.04914 | 111.4842x |
| 22 | round_22_rz-c-first-mma-no-accg-clear+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+lop3-prmt-dequant-5-ops+scale-folded-in-fp32-accum-domain | - | True | 0.04906 | 112.3350x |
| 23 | round_23_lds-64-single-vector-weight-fragment+rz-c-first-mma-no-accg-clear+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+lop3-prmt-dequant-5-ops | - | True | 0.04813 | 114.4122x |
| 24 | round_24_scale-prefetch-before-mma-loop+lds-64-single-vector-weight-fragment+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+rz-c-first-mma-no-accg-clear | - | True | 0.04915 | 112.2812x |
| 25 | round_25_2-way-unrolled-stage-loop+lds-64-single-vector-weight-fragment+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+rz-c-first-mma-no-accg-clear | - | True | 0.04904 | 111.7155x |
| 26 | round_26_5x4-warp-decomposition-half-the-ldmatrix+lds-128-single-vector-weight-fragment+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+rz-c-first-mma-no-accg-clear | - | True | 0.05306 | 103.5072x |
| 27 | round_27_a-fragment-software-pipelining-double-buffer+lds-64-single-vector-weight-fragment+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+rz-c-first-mma-no-accg-clear | - | True | 0.04915 | 104.3854x |
| 28 | round_28_stage-major-layout-shared-dram-window+lds-64-single-vector-weight-fragment+8-stage-cp-async-pipeline-deep-mlp+rz-c-first-mma-no-accg-clear+lop3-prmt-dequant-5-ops | - | True | 0.04813 | 113.1489x |
| 29 | round_29_refill-before-the-scale-fold+lds-64-single-vector-weight-fragment+sequential-per-block-weight-stream+8-stage-cp-async-pipeline-deep-mlp+rz-c-first-mma-no-accg-clear | - | True | 0.04894 | 111.5031x |
| 30 | round_30_stage-major-layout-shared-dram-window+refill-before-the-scale-fold+lds-64-single-vector-weight-fragment+8-stage-cp-async-pipeline-deep-mlp+rz-c-first-mma-no-accg-clear | - | True | 0.04883 | 112.9646x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 143,
  "gpu_invocations": 542,
  "cost_usd": 1.5874058620000004,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3814.307115153002,
  "input_tokens": 14495438,
  "output_tokens": 567527,
  "reasoning_tokens": 445517,
  "reasoning_tokens_reported_responses": 143,
  "reasoning_tokens_missing_responses": 0
}
```
