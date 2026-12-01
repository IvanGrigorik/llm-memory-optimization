```json
{
  "bottleneck": "Only 172 blocks on 142 SMs (~20% occupancy); 56.5% long-scoreboard stalls from unhidden weight-load global memory latency.",
  "optimisation method": "Split-K parallelism: split 4096 into S chunks so grid grows to ~688 blocks, lifting occupancy toward the 4-block register limit and hiding DRAM latency.",
  "modification plan": "Launch grid (n/64, S) where each block accumulates a partial 64x64 tile over its K-chunk into a fixed fp32 scratch; add a reduction kernel summing S partials into fp16 y."
}
```
