# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.6434

Best: round_04_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts at 14.4587x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 38.75 | 1.0000x |
| 1 | round_01_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 5.998 | 6.4527x |
| 2 | round_02_producer-consumer-conflicts+bank-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.842 | 13.6100x |
| 3 | round_03_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 3.033 | 12.7514x |
| 4 | round_04_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 2.676 | 14.4587x |
| 5 | round_05_load-balance-across-sms+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | False | - | - |
| 6 | round_06_load-balance-across-sms+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 6.103 | 6.3390x |
| 7 | round_07_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 3.175 | 12.1988x |
| 8 | round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 4.281 | 9.0494x |
| 9 | round_09_load-balance-across-sms+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 6.107 | 6.3504x |
| 10 | round_10_load-balance-across-sms+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 3.61 | 10.7345x |
| 11 | round_11_load-balance-across-sms+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.708 | 14.3291x |
| 12 | round_12_producer-consumer-conflicts+exposed-load-latency+missing-reuse | - | False | - | - |
| 13 | round_13_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 11.89 | 3.2603x |
| 14 | round_14_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.721 | 14.2806x |
| 15 | round_15_load-balance-across-sms+fused-epilogue-reduction+producer-consumer-conflicts+missing-reuse | - | True | 3.546 | 10.9272x |
| 16 | round_16_loop-unroll-for-constant-buffer-parity+producer-consumer-conflicts+missing-reuse | - | True | 2.71 | 14.3102x |
| 17 | round_17_interleaved-a-b-prefetch-issue+producer-consumer-conflicts+missing-reuse | - | True | 2.718 | 14.2456x |
| 18 | round_18_streaming-partial-stores+loop-unroll-for-constant-buffer-parity+producer-consumer-conflicts+missing-reuse | - | True | 3.758 | 10.3130x |
| 19 | round_19_shared-memory-carveout-hint+producer-consumer-conflicts+missing-reuse | - | True | 2.725 | 14.2700x |
| 20 | round_20_branchless-clamped-prefetch+loop-unroll-for-constant-buffer-parity+producer-consumer-conflicts+missing-reuse | - | True | 2.733 | 14.2353x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 67,
  "gpu_invocations": 600,
  "cost_usd": 0.643391952,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3118.181873182999,
  "input_tokens": 5305062,
  "output_tokens": 420054,
  "reasoning_tokens": 358551,
  "reasoning_tokens_reported_responses": 67,
  "reasoning_tokens_missing_responses": 0
}
```
