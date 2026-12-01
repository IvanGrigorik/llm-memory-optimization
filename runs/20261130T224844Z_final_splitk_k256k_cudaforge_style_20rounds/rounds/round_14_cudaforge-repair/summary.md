```json
{
  "critical_issue": "Missing #include <cstdint>; uint32_t used at lines 110 and 149 is undefined",
  "why_it_matters": "The translation unit never declares uint32_t (cuda_fp16.h/cuda_runtime.h/cstddef do not guarantee it), so compilation fails before any kernel can run.",
  "minimal_fix_hint": "Add #include <cstdint> (or <stdint.h>) to kernel.cuh."
}
```
