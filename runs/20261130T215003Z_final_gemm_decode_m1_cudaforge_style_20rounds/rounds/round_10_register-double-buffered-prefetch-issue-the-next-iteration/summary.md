```json
{
  "bottleneck": "DRAM saturated at 94.5% of peak (861 GB/s); 95% long-scoreboard stalls with only 8 in-flight uint4 B-loads per thread; B streamed once, no reuse possible.",
  "optimisation method": "Register double-buffered prefetch: issue the next iteration's eight uint4 B loads before consuming the current ones, doubling in-flight loads per thread from 8 to 16 to close the residual DRAM-efficiency gap.",
  "modification plan": "Unroll the K loop by 2; load rows 0-7 of step+8 into a second register set before the FMA block, then alternate buffers each iteration. Keep 8 FP32 accumulators, same grid, THREADS and launch."
}
```
