```json
{
  "bottleneck": "Shallow 2-stage cp.async pipeline causes long scoreboard (24%) and barrier (17%) stalls; occupancy is already maxed at 3 blocks/SM.",
  "optimisation method": "Deepen pipeline to 4 stages by setting BK=16, keeping 3 blocks/SM (32KB smem) and using one barrier per iteration.",
  "modification plan": "Set BK=16, STAGES=4, adjust A swizzle to row&1, load one 16B chunk per thread, restructure loop to issue load for stage i+3 before compute with cp_async_wait<2>."
}
```
