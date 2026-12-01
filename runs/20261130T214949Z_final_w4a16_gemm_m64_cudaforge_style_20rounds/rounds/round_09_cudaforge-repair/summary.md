```json
{
  "critical_issue": "No clear correctness issue found; racecheck likely false-positive on mbarrier/cp.async.",
  "why_it_matters": "The kernel uses mbarrier and cp.async for producer-consumer synchronization; compute-sanitizer racecheck may not model these primitives correctly, causing exit 99.",
  "minimal_fix_hint": "Replace mbarrier handshakes with __syncthreads or add explicit __threadfence_block fences around them."
}
```
