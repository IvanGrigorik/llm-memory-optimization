```json
{
  "bottleneck": "Shared-memory B staging and ldmatrix cause 22.5% short-scoreboard stalls and limit occupancy to 3 blocks.",
  "optimisation method": "Dequantize int4 weights directly into MMA B registers from a pre-packed fragment layout, removing shared B tiles and B ldmatrix.",
  "modification plan": "Repack weights in prepare_w4a16_weights to per-warp m16n8k16 fragment order; in the main kernel load fragment words, decode with LUT, and feed mma directly, deleting Bs shared memory, B ldmatrix, and related syncs."
}
```
