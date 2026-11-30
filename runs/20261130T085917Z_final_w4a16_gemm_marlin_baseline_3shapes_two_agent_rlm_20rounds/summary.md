# Optimization result

Benchmark: memory_w4a16_gemm_marlin
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $2.3486

Best: round_16_rollback-of-round-15-prefetch-hint-and-3-stage-m-16-depth+hoist-the-scale-fragment-load-out-of-the-k-sub-tile-loop at 1.0553x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.04301 | 1.0000x |
| 1 | round_01_global-atomics-and-cross-block-exchange+producer-consumer-conflicts+hoisted-launch-attribute-setup | 0 | True | 0.04294 | 1.0095x |
| 2 | round_02_producer-consumer-conflicts+per-stage-scale-ring-drop-inner-loop-barrier | 1 | True | 0.04301 | 0.9487x |
| 3 | round_03_producer-consumer-conflicts+barrier-amortization-via-deeper-k-tile-thread-k-64-128 | 1 | True | 0.04301 | 1.0012x |
| 4 | round_04_host-launch-path-overhead-removal-cache-device-config+one-time-kernel-attribute-setup-in-prepare | 1 | True | 0.04301 | 1.0082x |
| 5 | round_05_producer-consumer-conflicts+barrier-amortization-via-deeper-k-tile-thread-k-64-128+shallow-split-k-thread-n-256-128-cuts-reduce-depth-4-2 | 1 | True | 0.04301 | 1.0116x |
| 6 | round_06_global-atomics-and-cross-block-exchange+uniform-single-strip-grid-for-m-16-86-blocks-no-k-split | 5 | True | 0.04301 | 1.0379x |
| 7 | round_07_per-block-contiguous-weight-repack-in-prepare+sequential-per-block-dram-streams-8-kb-bursts | 6 | True | 0.04221 | 1.0475x |
| 8 | round_08_producer-consumer-conflicts+synchronous-a-staging-frees-prefetch-depth-for-b | 7 | True | 0.04506 | 0.8850x |
| 9 | round_09_b-first-cp-async-issue-order+rollback-of-round-8-synchronous-a-staging | 7 | True | 0.04275 | 1.0448x |
| 10 | round_10_per-instantiation-cp-async-issue-order-template-selected+a-first-for-m-16-b-first-for-m-16 | 9 | True | 0.0429 | 1.0425x |
| 11 | round_11_producer-consumer-conflicts+halve-the-m-16-tile-height-172-blocks-6-stages-2x-b-depth+straight-line-cp-async-issue-order-no-lambda-factoring | 10 | True | 0.04301 | 0.9539x |
| 12 | round_12_producer-consumer-conflicts+deeper-b-prefetch-for-m-16-8-stages-100-352-b+rollback-of-round-11-tile-height-split | 10 | True | 0.04291 | 1.0436x |
| 13 | round_13_launch-cost-cut-3-stages-keeps-m-16-under-48-kb-smem+fixed-per-call-overhead-reduction | 12 | True | 0.04258 | 1.0465x |
| 14 | round_14_barrier-hoisting-batch-all-m-blocks-in-the-k-group-reduce+tail-barrier-reduction-12-3-syncthreads-for-m-64 | 13 | True | 0.04301 | 1.0430x |
| 15 | round_15_l2-256b-prefetch-hint-on-the-weight-stream+rollback-of-round-14-batched-reduce+m-16-stage-depth-4-3-74-496-b | 13 | True | 0.04301 | 1.0217x |
| 16 | round_16_rollback-of-round-15-prefetch-hint-and-3-stage-m-16-depth+hoist-the-scale-fragment-load-out-of-the-k-sub-tile-loop | 13 | True | 0.04211 | 1.0553x |
| 17 | round_17_wider-n-tile-for-m-16-halves-a-s-l2-traffic-43-blocks+shallower-k-group-reduce-for-m-16-4-way-2-way | 16 | True | 0.04278 | 0.9123x |
| 18 | round_18_grid-lockstep-weight-layout-k-tile-major-strips+rollback-of-round-17-wide-n-config | 16 | True | 0.04301 | 1.0439x |
| 19 | round_19_static-shared-memory-for-m-16-no-opt-in-no-dyn-smem+pin-l1-shared-carveout-once-in-prepare | 16 | True | 0.04198 | 1.0525x |
| 20 | round_20_double-m-16-prefetch-depth-at-unchanged-carveout-4-stages+depth-a-b-at-fixed-l1-shared-partition | 19 | True | 0.04218 | 1.0538x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 351,
  "gpu_invocations": 1015,
  "cost_usd": 2.348620274,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 10847.863410403006,
  "input_tokens": 19337587,
  "output_tokens": 1542642,
  "reasoning_tokens": 1193321,
  "reasoning_tokens_reported_responses": 351,
  "reasoning_tokens_missing_responses": 0
}
```
