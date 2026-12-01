```json
{
  "bottleneck": "Barrier stalls (31.5%) from shallow 4-stage cp.async pipeline; L2 at 63% and tensor pipe at 8.9% indicate latency/throughput headroom.",
  "optimisation method": "Increase cp.async pipeline depth from 4 to 5 stages (92 KB shared memory) to keep one extra 12 KB load group in flight, hiding L2 latency and reducing barrier waits.",
  "modification plan": "Set STAGES=5; update SHARED_BYTES; change main wait to cp_async_wait<3>(), then drain with <2>, <1>, <0> for the last three iterations."
}
```
