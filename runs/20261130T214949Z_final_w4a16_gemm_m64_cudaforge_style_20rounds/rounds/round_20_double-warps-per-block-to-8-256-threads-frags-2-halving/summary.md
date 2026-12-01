```json
{
  "bottleneck": "Low occupancy: 21% active warps, shared-memory-limited to 3 blocks x 4 warps, causing 41% long-scoreboard stalls on weight loads.",
  "optimisation method": "Double warps per block to 8 (256 threads, FRAGS=2), halving per-warp N tile and accumulators so 3 blocks yield 24 warps/SM.",
  "modification plan": "Set THREADS=256, WARPS=8, FRAGS=2; change n_idx/n0 to warp_id*(FRAGS*8)+frag*8; make load_A_stage one cp.async per thread; keep BN=128 and launch_bounds(256,3)."
}
```
