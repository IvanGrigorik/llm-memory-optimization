# Optimization result

Benchmark: gemm_decode_m32
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1309

Best: round_08_producer-consumer-conflicts at 1.5843x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.8632 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads+bank-conflicts | 0 | True | 0.5466 | 1.4949x |
| 2 | round_02_producer-consumer-conflicts | 1 | True | 0.5407 | 1.5073x |
| 3 | round_03_producer-consumer-conflicts | 2 | True | 0.5425 | 1.5724x |
| 4 | round_04_producer-consumer-conflicts+bank-conflicts | 3 | True | 0.5427 | 1.5104x |
| 5 | round_05_producer-consumer-conflicts | 3 | True | 0.5415 | 1.5053x |
| 6 | round_06_global-atomics-and-cross-block-exchange | 3 | True | 0.5591 | 1.4570x |
| 7 | round_07_producer-consumer-conflicts | 3 | True | 0.5427 | 1.5828x |
| 8 | round_08_producer-consumer-conflicts | 7 | True | 0.5427 | 1.5843x |
| 9 | round_09_producer-consumer-conflicts | 8 | True | 0.5437 | 1.5008x |
| 10 | round_10_producer-consumer-conflicts | 8 | True | 0.5499 | 1.4801x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 53,
  "gpu_invocations": 322,
  "cost_usd": 0.13088110000000003,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 714.8358698860029,
  "input_tokens": 627771,
  "output_tokens": 136208,
  "reasoning_tokens": 92983,
  "reasoning_tokens_reported_responses": 53,
  "reasoning_tokens_missing_responses": 0
}
```
