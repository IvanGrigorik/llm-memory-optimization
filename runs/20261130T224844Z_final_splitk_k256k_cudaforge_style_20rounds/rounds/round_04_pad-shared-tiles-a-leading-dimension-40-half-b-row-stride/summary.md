```json
{
  "bottleneck": "Shared-memory bank conflicts and 16B-misaligned B tiles stall wmma ldmatrix loads (short scoreboard 23.3%, tensor pipe only 9.9%).",
  "optimisation method": "Pad shared tiles: A leading dimension 40 half, B row stride 24 half (tile stride 384); use 2-stage cp.async double buffering to keep two blocks/SM.",
  "modification plan": "Set STAGES=2 and SHARED_BYTES=45056; update load_stage strides/ldm to 40/24; issue next-stage cp.async before compute to overlap."
}
```
