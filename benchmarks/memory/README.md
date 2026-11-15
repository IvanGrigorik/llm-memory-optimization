# Memory suite

Five benchmarks chosen so that, together, they exercise all nine strategies in `memory_optimization_strategy.json`.

| Benchmark | Folder | Manifest | Main strategies |
|---|---|---|---|
| Transpose, 8192×8192 float32 | `memory/transpose` | `manifests/memory_transpose.yaml` | Uncoalesced access, Bank conflicts, Unvectorized loads |
| GEMM, FP16 → FP32, 4096³ | `memory/gemm` | `manifests/memory_gemm.yaml` | Producer-consumer conflicts, Exposed load latency, Missing reuse, Bank conflicts |
| Histogram, 64M int32 into 256 bins | `memory/histogram` | `manifests/memory_histogram.yaml` | Global atomics and cross-block exchange, Bank conflicts |
| Hotspot3D stencil | `rodinia/hotspot3d` (existing) | `manifests/rodinia_hotspot3d.yaml` | Missing reuse, Exposed load latency |
| LayerNorm, 16×4194304 | `kernelbench/layernorm` (existing) | `manifests/kernelbench_layernorm.yaml` | Unfused kernels, Global atomics and cross-block exchange, Unvectorized loads, Over-wide data types |

Each new folder has:
- **`driver.cu`:** immutable. It holds a fixed shape table selected by `--size`, seeded inputs, an independent CPU reference, `check`/`time`/`profile` modes, and a bounded 2048-value output sample.
- **`kernel.cuh`:** the editable baseline, round 0.

The baselines are the textbook first version, deliberately not tuned:

| Baseline | What it does | Time on the RTX 6000 Ada | Profile |
|---|---|---|---|
| Transpose | One thread per element. Reads are coalesced, writes are strided. | 1.47 ms | 32 sectors per store request |
| GEMM | WMMA tensor cores, 64×64 block tile, one synchronous shared-memory stage, scalar loads, no padding | 3.7 ms, about 37 TFLOPS | 268M shared bank conflicts |
| Histogram | One global `atomicAdd` per element | 9.1 ms, about 30 GB/s | atomic contention on the central bins |

Run all five, 10 rounds each, one after the other:

```bash
scripts/run_memory_suite.sh 1   # GPU 1; configs in configs/memory_suite/
```
