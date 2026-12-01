```json
{
  "critical_issue": "prepare_w4a16_weights and launch_w4a16_gemm are undefined in driver.cu; header definitions never reach the TU",
  "why_it_matters": "Compilation aborts (plus omp.h parse errors), so the binary never builds and no kernel runs; the reported error is exactly these missing entry points.",
  "minimal_fix_hint": "Put both functions in kernel.cuh, included before use, and keep omp.h out of the nvcc TU"
}
```
