```json
{
  "bottleneck": "Barrier stalls (19.15%) from __syncthreads every BK=16 K-tile dominate, leaving tensor pipe at 2.35%.",
  "optimisation method": "Double BK to 32 and use 2-stage cp.async double buffering, preserving 32KB shared memory and 3 blocks/SM occupancy.",
  "modification plan": "Set BK=32, STAGES=2; each thread issues two 16B cp.async chunks; unroll two k16 ldmatrix/mma sub-steps per loop; retain swizzle."
}
```
