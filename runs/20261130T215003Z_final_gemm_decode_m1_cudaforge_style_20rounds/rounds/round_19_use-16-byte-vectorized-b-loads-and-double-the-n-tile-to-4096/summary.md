```json
{
  "bottleneck": "DRAM bandwidth saturation (94.7% peak) from streaming B with 8-byte loads; long-scoreboard stalls dominate.",
  "optimisation method": "Use 16-byte vectorized B loads and double the N-tile to 4096, halving K-splits to 64 while keeping full occupancy.",
  "modification plan": "Set BN=4096, K_SPLITS=64, COLS_PER_THREAD=8; replace uint2 with uint4 loads; maintain 8 accumulators; keep 512 threads and __launch_bounds__(512,3)."
}
```
