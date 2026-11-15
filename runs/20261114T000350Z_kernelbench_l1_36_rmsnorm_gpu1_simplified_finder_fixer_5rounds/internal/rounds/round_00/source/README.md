# KernelBench RMSNorm task adapter

Pinned upstream task: `ScalingIntelligence/KernelBench` commit
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, level 1 task 36.
`reference.py` is an unchanged copy of the MIT-licensed upstream task.
`provenance.json` records its hash. The canonical performance tensor is
**112 x 64 x 512 x 512 float32** (7.5 GiB), normalized over its features
dimension (dim 1). The native interface sees it as batch 112 x features 64 x
inner 262144, so the 64 values of one position are 1 MiB apart in memory.

Only `kernel.cuh` is editable. It starts with a straightforward two-kernel CUDA
RMSNorm: one thread per position writes 1/rms to a temporary buffer, then one
thread per element divides. It reads the input twice and uses scalar loads and
64-bit division per element. It is already faster than PyTorch, which runs
about five separate kernels (`x**2`, `mean`, `+eps`, `sqrt`, `/`). Moving the
input once and the output once (16.1 GB) bounds the kernel at about 17 ms on
this 960 GB/s GPU. `bridge.cu` exposes an immutable C ABI. `build.py`, shared with
the Softmax adapter, compiles the CUDA library and emits an executable Python
launcher that verifies the library's SHA-256 before loading.

The immutable driver compares **every output element** against PyTorch with
absolute and relative tolerance `1e-4`, one batch at a time to bound GPU memory,
and verifies the input is unchanged against a host copy. Supplementary cases
cover features 5, 33 and 256 (so a kernel hard-coded for 64 fails), an inner
size of 1, constant input, ragged inner sizes, and normal data scaled by 1e-3,
whose mean square is far below eps, so eps must be inside the square root.

CUDA-event timing excludes compilation, allocation, imports and generation;
output is preallocated and the supplied PyTorch CUDA stream must be used.
`launch_rmsnorm` may launch several kernels and use temporary device memory on
that stream. The optimizer's speedup is **versus the frozen CUDA
seed**. After a completed run, `scripts/kernelbench_compare.py` saves a paired
CUDA-event comparison with PyTorch. This is an adapted KernelBench task
experiment, not an official aggregate KernelBench score.

NCU selects the literal `rmsnorm_kernel` launch. If a revision splits the work
across several kernels, keep that name on the main one.

Run from the project root after sourcing `scripts/local_cuda_env.sh`:

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/memopt optimize \
  --benchmark benchmarks/manifests/kernelbench_rmsnorm.yaml \
  --config configs/kernelbench_rmsnorm_strategy.yaml
```
