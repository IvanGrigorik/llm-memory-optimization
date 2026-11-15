# KernelBench LayerNorm task adapter

Pinned upstream task: `ScalingIntelligence/KernelBench` commit
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, level 1 task 40.
`reference.py` is an unchanged copy of the MIT-licensed upstream task.
`provenance.json` records its hash. The canonical performance tensor is
**16 x 64 x 256 x 256 float32**, normalized over its last three dimensions.
The native interface sees it as 16 rows of 4194304 elements.

Only `kernel.cuh` is editable. It starts with a straightforward one-block-per-row
CUDA LayerNorm with separate mean, variance and write passes. With 16 rows that
seed launches only 16 blocks, so it uses a small fraction of the GPU; it is
slower than PyTorch. `bridge.cu` exposes an immutable C ABI to PyTorch tensors.
`build.py`, shared with the Softmax adapter, compiles the CUDA library and emits
an executable Python launcher that verifies the library's SHA-256 before loading.

The immutable driver compares **every output element** against PyTorch with
absolute and relative tolerance `1e-4`, and verifies that input, weight and bias
are unchanged. The canonical case uses the upstream uniform[0,1) input and the
default affine parameters, weight ones and bias zeros. Supplementary correctness
cases use random normal weight and bias, so ignoring either fails. They also
cover constant rows, where the output must equal the bias, and normal data with
a +50 offset. On that case, variance computed as `E[x^2] - E[x]^2` in float32
exceeds the tolerance, while two-pass, Welford or shifted-sum variance passes.

CUDA-event timing excludes compilation, allocation, imports and generation;
output is preallocated and the supplied PyTorch CUDA stream must be used.
`launch_layernorm` may launch several kernels and use temporary device memory
on that stream. The optimizer's speedup is **versus the frozen CUDA
seed**. After a completed run, `scripts/kernelbench_compare.py` saves a paired
CUDA-event comparison with PyTorch. This is an adapted KernelBench task
experiment, not an official aggregate KernelBench score.

NCU selects the literal `layernorm_kernel` launch. If a revision splits the work
across several kernels, keep that name on the main one. The executable is a
Python launcher, so this adapter does not provide executable-based SASS
extraction; the profiler records that limitation.

Run from the project root after sourcing `scripts/local_cuda_env.sh`:

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/memopt optimize \
  --benchmark benchmarks/manifests/kernelbench_layernorm.yaml \
  --config configs/kernelbench_layernorm_strategy.yaml
```
