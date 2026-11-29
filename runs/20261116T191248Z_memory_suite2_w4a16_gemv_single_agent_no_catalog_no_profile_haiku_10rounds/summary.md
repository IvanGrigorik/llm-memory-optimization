# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.2512

Best: round_06_read-only-cache-loads-for-x-and-scales+streaming-evict-first-weight-loads+hoisted-x-conversion-across-columns+double-buffered-prefetch at 18.9142x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.24 | 1.0000x |
| 1 | round_01_coalesced-uint4-weight-streaming+smem-x-staging-conflict-free-layout+warp-register-blocking-4-columns+double-buffered-next-pass-prefetch | - | True | 1.646 | 6.1760x |
| 2 | round_02_hoist-x-conversion-across-columns+unpack-once-per-word-reuse-over-rows+coalesced-uint4-weight-loads+double-buffered-prefetch | - | True | 0.5739 | 17.6910x |
| 3 | round_03_streaming-evict-first-weight-loads+hoisted-x-conversion-across-columns+coalesced-uint4-weight-loads+double-buffered-prefetch | - | True | 0.5467 | 18.5878x |
| 4 | round_04_higher-occupancy-via-launch-bounds+streaming-evict-first-weight-loads+hoisted-x-conversion-across-columns+double-buffered-prefetch | - | True | 0.8796 | 11.5843x |
| 5 | round_05_16-warps-per-block-halves-x-refills+streaming-evict-first-weight-loads+hoisted-x-conversion-across-columns+double-buffered-prefetch | - | True | 0.555 | 18.3287x |
| 6 | round_06_read-only-cache-loads-for-x-and-scales+streaming-evict-first-weight-loads+hoisted-x-conversion-across-columns+double-buffered-prefetch | - | True | 0.5454 | 18.9142x |
| 7 | round_07_smaller-blocks-finer-wave-granularity+streaming-evict-first-weight-loads+hoisted-x-conversion-across-columns+double-buffered-prefetch | - | True | 0.558 | 18.2030x |
| 8 | round_08_coalesced-evict-first-weight-loads+smem-x-staging-one-barrier-per-pass+hoisted-x-conversion-across-columns+parallel-lane-output-stores | - | True | 0.5528 | 18.6689x |
| 9 | round_09_coalesced-evict-first-weight-loads+smem-x-staging-one-barrier-per-pass+hoisted-x-conversion-across-columns+compact-pass-loop-no-unrolling | - | True | 0.5446 | 18.7032x |
| 10 | round_10_weight-loads-issued-before-x-fill+coalesced-evict-first-weight-loads+smem-x-staging-one-barrier-per-pass+hoisted-x-conversion-across-columns | - | True | 0.5509 | 18.7571x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 21,
  "gpu_invocations": 453,
  "cost_usd": 0.2512135,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 733.2709639189998,
  "input_tokens": 1859750,
  "output_tokens": 130477,
  "reasoning_tokens": 61784,
  "reasoning_tokens_reported_responses": 21,
  "reasoning_tokens_missing_responses": 0
}
```
