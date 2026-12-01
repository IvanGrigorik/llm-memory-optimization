```json
{
  "bottleneck": "Barrier stalls (32.3%) from __syncthreads every BK=16 tile; tensor pipe is only 7.7%, so MMA is starved by tiny shared-memory stages.",
  "optimisation method": "Increase K-tile depth to BK=32 with two WMMA K-steps per staged tile, halving __syncthreads and shared-memory load overhead.",
  "modification plan": "Set BK=32, keep 4 stages, adjust A_LD/B_LD padding and cp.async chunk mapping, then issue two WMMA K-steps per stage before __syncthreads."
}
```
