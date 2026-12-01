```json
{
  "bottleneck": "Long scoreboard stalls (95.5%) from global loads; DRAM at 95.66% but 64-way split-K adds unnecessary atomicAdd overhead.",
  "optimisation method": "Reduce K_SPLITS from 64 to 16, cutting atomicAdd operations 4x while keeping 112 blocks (enough to saturate DRAM).",
  "modification plan": "Set K_SPLITS=16 and K_PER_SPLIT=512; keep BN=4096, THREADS=512, unroll 4, and the memset; grid becomes (7,16)."
}
```
