```json
{
  "bottleneck": "Long-scoreboard stalls at 48%: serialized load-sync-compute leaves DRAM latency unhidden, so tensor pipes idle at 8% and DRAM at only 39% of peak.",
  "optimisation method": "Double-buffered cp.async software pipeline overlapping next-tile x and packed int4 weight global loads with current-tile WMMA compute.",
  "modification plan": "Add a second smem stage: issue cp.async for the next x and packed_w tile into the alternate stage, compute the current tile, then __pipeline_wait_prior and unpack int4-to-fp16 before syncing."
}
```
