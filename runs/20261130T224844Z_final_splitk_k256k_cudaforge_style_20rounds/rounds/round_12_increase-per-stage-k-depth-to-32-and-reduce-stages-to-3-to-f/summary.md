{
  "bottleneck": "Barrier stalls (30.3% warp cycles) and only 8.7% tensor-pipe utilization caused by __syncthreads every BK=16 MMA tile.",
  "optimisation method": "Increase per-stage K depth to 32 and reduce STAGES to 3 to fit 96 KiB shared memory, amortizing each barrier over twice the MMA work.",
  "modification plan": "Set BK=32, adjust A_LD/B_LD padding, use STAGES=3, unroll two K=16 WMMA steps per stage, and retain cp.async pipeline with split-K atomic output."
}
