```json
{
  "bottleneck": "Long-scoreboard stalls (62%) with register-limited occupancy (4 blocks/SM, 59% warps active); memory latency not fully hidden despite ~97% DRAM utilization.",
  "optimisation method": "Raise occupancy/memory-level parallelism by cutting live registers so 6 blocks/SM fit, increasing in-flight global loads to hide latency and saturate DRAM.",
  "modification plan": "Process B's 8 rows in two groups of 4 (halve live uint4 registers), set __launch_bounds__(256,6); more concurrent warps keep loads in flight toward peak DRAM."
}
```
