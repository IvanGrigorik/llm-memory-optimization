```json
{
  "bottleneck": "DRAM-bandwidth bound (96.4% peak) with 98% long-scoreboard stalls on B loads; only 112 blocks leave 30 of 142 SMs idle, limiting memory-level parallelism.",
  "optimisation method": "Raise grid occupancy to fill all 142 SMs: increase K_SPLITS to 32 (224 blocks, ~1.6 blocks/SM) so more in-flight B loads hide memory latency.",
  "modification plan": "Set K_SPLITS=32 (K_PER_SPLIT=256); grid becomes 7x32=224 blocks filling all SMs with 2 blocks/SM; keep uint4 coalesced B loads, unroll, and existing atomicAdd/memset correctness."
}
```
