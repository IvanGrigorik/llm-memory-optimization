```json
{
  "bottleneck": "L2 throughput 72% and 26% barrier stalls from 128x128 tile with split-K=4 and 2-stage cp.async.",
  "optimisation method": "Enlarge block tile to 256x128, use 1024 threads and split-K=8, and deepen cp.async to 3 stages to cut B loads and hide latency.",
  "modification plan": "Set BM=256, THREADS=1024, SPLIT_K=8, STAGES=3, launch_bounds(1024,1); keep A_LD=40/B_LD=24; preload 2 stages and use cp_async_wait<2>."
}
```
