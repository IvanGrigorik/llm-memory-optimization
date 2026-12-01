```json
{
  "critical_issue": "mbarrier.try_wait.parity requires sm_90; target arch is lower, so ptxas fails.",
  "why_it_matters": "The inline-PTX wait instruction is Hopper-only; compiling for sm_80/sm_86 aborts, so no kernel is produced and the whole build fails.",
  "minimal_fix_hint": "Replace try_wait.parity with sm_80-compatible mbarrier.test_wait, or use __syncthreads/cp.async waits."
}
```
