# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2318

Best: round_08_cache-streaming-ldcs-weight-loads+hoist-weight-loads-above-barrier+coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory at 18.6230x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.34 | 1.0000x |
| 1 | round_01_coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory+4-output-columns-per-warp-x-reuse+prmt-nibble-unpack | - | True | 0.5581 | 18.5760x |
| 2 | round_02_lower-registers-for-higher-occupancy+4-k-inner-steps+coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory | - | True | 0.5704 | 18.1679x |
| 3 | round_03_larger-block-covers-32-columns+2048-k-staged-tile-halves-barriers+coalesced-uint4-weight-streaming+vectorized-float4-output-store | - | True | 0.5632 | 18.4036x |
| 4 | round_04_hoist-weight-loads-above-barrier+coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory+4-output-columns-per-warp | - | True | 0.559 | 18.5430x |
| 5 | round_05_vectorized-float4-output-store+hoist-weight-loads-above-barrier+coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory | - | True | 0.5583 | 18.5760x |
| 6 | round_06_1kb-contiguous-weight-burst-per-column+2048-k-shared-tile-256-threads+coalesced-uint4-weight-streaming+vectorized-float4-output-store | - | True | 0.558 | 18.5659x |
| 7 | round_07_8-output-columns-per-warp+halved-shared-load-traffic+coalesced-uint4-weight-streaming+hoist-weight-loads-above-barrier | - | True | 0.6072 | 17.0852x |
| 8 | round_08_cache-streaming-ldcs-weight-loads+hoist-weight-loads-above-barrier+coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory | - | True | 0.5571 | 18.6230x |
| 9 | round_09_6-output-columns-per-warp+cache-streaming-ldcs-weight-loads+coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory | - | True | 0.5601 | 18.5224x |
| 10 | round_10_streaming-stcs-output-stores+cache-streaming-ldcs-weight-loads+coalesced-uint4-weight-streaming+fp32-x-staging-in-padded-shared-memory | - | True | 0.5581 | 18.5964x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 464,
  "cost_usd": 0.23179499,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1554.8016777299927,
  "input_tokens": 1840435,
  "output_tokens": 174940,
  "reasoning_tokens": 123593,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
