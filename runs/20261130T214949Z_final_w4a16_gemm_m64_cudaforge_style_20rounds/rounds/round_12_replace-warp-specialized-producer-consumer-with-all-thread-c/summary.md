```json
{
  "bottleneck": "Producer warp dequantization is imbalanced with consumer warps: barrier stalls 20.7%, tensor pipe 9.4%, active warps 35.7%.",
  "optimisation method": "Replace warp-specialized producer/consumer with all-thread cooperative B dequantization and 8 MMA warps, double-buffered smem, one __syncthreads per K stage.",
  "modification plan": "Rewrite load_w4a16_stage for 256 threads (2 threads/row, 8 half2 each); assign 4 output fragments per warp; all threads load next stage, compute current, then sync."
}
```
