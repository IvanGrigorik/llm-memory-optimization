{
  "bottleneck": "L2 bandwidth near saturation (83%) from 128x128 CTA tiles refetching A and B eight times each; tensor pipe only 13.5%.",
  "optimisation method": "Retile to 256x128 CTA with 1024 threads, BK=16, four-stage cp.async, and 64-register cap to cut L2 operand traffic ~25% and double active warps.",
  "modification plan": "Set BM=256, BN=128, THREADS=1024, BK=16, STAGES=4, A_LD=24; map 8x4 warps of 32x32; adjust A/B cp.async chunk mapping; use __launch_bounds__(1024,1)."
}
