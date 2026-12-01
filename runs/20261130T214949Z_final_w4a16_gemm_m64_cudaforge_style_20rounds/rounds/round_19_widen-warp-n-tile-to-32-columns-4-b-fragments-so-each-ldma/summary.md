```json
{
  "bottleneck": "L1TEX/shared pipe 75% saturated: warp N tile of 8 forces one ldmatrix.x4 per MMA (no A-fragment reuse); tensor pipe only 11%.",
  "optimisation method": "Widen warp N tile to 32 columns (4 B fragments) so each ldmatrix'd A fragment feeds 4 MMAs, cutting shared-memory/L1TEX traffic ~3x.",
  "modification plan": "Set BN=128 with 4 warps (THREADS=128), 32 n-cols/warp, SPLIT_K=8 to keep 688 blocks; keep 4 accumulator sets and reuse each A register quad across the 4 B fragments."
}
```
