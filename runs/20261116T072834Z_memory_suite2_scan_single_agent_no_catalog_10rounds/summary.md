# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2370

Best: round_10_28-mb-l2-tiled-single-pass+spill-free-thread-0-warp-prefix-table+hardware-warp-reduce-shorter-backoff+static-scratch-one-launch-per-call at 2.2276x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.874 | 1.0000x |
| 1 | round_01_vectorized-uint4-loads-stores+warp-shuffle-block-scan-no-shared-tile+three-pass-reduce-scan-propagate+removed-strided-in-place-add-pass | - | True | 4.494 | 1.3030x |
| 2 | round_02_l2-tiled-single-pass+persistent-kernel-grid-barrier+occupancy-sized-grid+uint4-traffic-warp-shuffle-scan | - | True | 3.205 | 1.8276x |
| 3 | round_03_static-device-scratch-no-per-call-alloc+1-syncthreads-per-scan-iteration+l2-tiled-single-pass+persistent-kernel-grid-barrier | - | True | 2.659 | 2.2034x |
| 4 | round_04_bigger-l2-segment-half-the-barriers+streaming-evict-first-stores+cached-grid-size-query+l2-tiled-single-pass | - | True | 3.413 | 1.7169x |
| 5 | round_05_28-mb-l2-segment-proven-reuse+partial-unroll-to-remove-spills+cached-grid-size-query+single-pass-read-once-write-once | - | True | 2.684 | 2.1828x |
| 6 | round_06_768-thread-blocks-284-dram-streams+28-mb-l2-segment+single-pass-read-once-write-once+persistent-kernel-grid-barrier | - | True | 2.698 | 2.1716x |
| 7 | round_07_restore-best-28-mb-l2-tiled-config+l1-bypassing-ldcg-loads+cached-grid-size-query+static-scratch-one-launch-per-call | - | True | 2.658 | 2.2047x |
| 8 | round_08_spill-free-thread-0-warp-prefix-scan+static-scratch-one-launch-per-call+28-mb-l2-segment-single-pass+cached-grid-size-query | - | True | 2.634 | 2.2259x |
| 9 | round_09_parity-buffered-warp-prefix-table+warp-0-shuffle-prefix-scan+28-mb-l2-segment-single-pass+static-scratch-one-launch-per-call | - | True | 2.648 | 2.2140x |
| 10 | round_10_28-mb-l2-tiled-single-pass+spill-free-thread-0-warp-prefix-table+hardware-warp-reduce-shorter-backoff+static-scratch-one-launch-per-call | - | True | 2.632 | 2.2276x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 464,
  "cost_usd": 0.237008198,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1558.038445594997,
  "input_tokens": 1836889,
  "output_tokens": 193854,
  "reasoning_tokens": 137421,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
