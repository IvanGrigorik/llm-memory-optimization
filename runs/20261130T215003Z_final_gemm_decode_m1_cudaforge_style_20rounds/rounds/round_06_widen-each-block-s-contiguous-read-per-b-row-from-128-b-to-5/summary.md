```json
{
  "bottleneck": "DRAM read bandwidth saturated: 96.7% bus busy, 96.9% long-scoreboard stalls, 881 of 960 GB/s; residual loss is DRAM row-locality and write traffic.",
  "optimisation method": "Widen each block's contiguous read per B row from 128 B to 512 B (BN 64->256, 8 K-splits) so DRAM row activations amortise over 4x more data, raising effective bandwidth.",
  "modification plan": "Set BN=256, K_SPLITS=8, THREADS=256; col_group=tid&31, kg=tid>>5, K_PER_KG=128, grid(112,8). Warp then reads 512 B contiguous per row; keep uint4 loads and 8 FP32 accumulators."
}
```
