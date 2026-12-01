```json
{
  "bottleneck": "DRAM bandwidth is saturated at 95%, but 448 blocks exceed the 426-block concurrent capacity (3 blocks/SM), creating a tail wave that wastes ~5% bandwidth.",
  "optimisation method": "Use 256-thread blocks with 6 blocks/SM by removing shared-memory A and reading it via __ldg, so all 448 blocks are resident in one wave.",
  "modification plan": "Set THREADS=256, KG=32, K_PER_KG=256; delete As2 shared and its load/sync; read A from global via __ldg; set __launch_bounds__(256,6); update WARPS=8 and final reduction."
}
```
