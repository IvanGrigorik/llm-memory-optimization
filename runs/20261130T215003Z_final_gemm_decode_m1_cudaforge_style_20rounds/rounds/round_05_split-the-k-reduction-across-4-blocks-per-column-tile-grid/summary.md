```json
{
  "bottleneck": "448-block grid underfills 142 SMs at 6 blocks/SM capacity, capping occupancy at 52% and memory-latency hiding; 98% long-scoreboard stalls.",
  "optimisation method": "Split the K reduction across 4 blocks per column tile (grid 1792) so all SMs reach full 6-block occupancy, accumulating partials with atomicAdd into C.",
  "modification plan": "Zero C via cudaMemsetAsync in launch_gemm; launch grid (N/BN, 4) where each block sums its K/4 slice; replace the final C store with atomicAdd of the 64 reduced columns."
}
```
