```json
{
  "critical_issue": "Call to undefined intrinsic __synchronize() instead of __syncthreads()",
  "why_it_matters": "Compilation aborts with 'identifier __synchronize is undefined', so the kernel never builds or runs; also the barrier is required before reusing the shared-memory stage.",
  "minimal_fix_hint": "Replace __synchronize(); with __syncthreads();"
}
```
