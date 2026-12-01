```json
{
  "bottleneck": "Grid has only 224 blocks (1.6/SM), so achieved occupancy is 51.9% and long-scoreboard stalls reach 98.2% while DRAM is already 95.8%.",
  "optimisation method": "Halve BN to 2048 to double grid blocks to 448, filling three 512-thread blocks per SM and hiding global-load latency; keep K_SPLITS=32 to avoid extra atomics.",
  "modification plan": "Set BN=2048, COLS_PER_WARP=128, COLS_PER_THREAD=4; replace uint4 load with uint2/two __half2 and four accumulators; launch grid (N/2048, 32)."
}
```
