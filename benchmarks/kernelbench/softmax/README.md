# KernelBench Softmax task adapter

Pinned upstream task: `ScalingIntelligence/KernelBench` commit
`423217d9fda91e0c2d67e4a43bf62f96f6d104f1`, level 1 task 23.
`reference.py` is an unchanged copy of the MIT-licensed upstream task.
`provenance.json` records its hash. The canonical performance tensor is
**4096 x 393216 float32**, reducing over dimension 1.

Only `kernel.cuh` is editable. It starts with a straightforward stable,
three-pass, one-block-per-row CUDA softmax. `bridge.cu` exposes an immutable C
ABI to PyTorch tensors. `build.py` compiles the CUDA library and emits an
executable Python launcher that verifies the library's SHA-256 before loading.
The isolated `.venv-kernelbench` environment uses PyTorch `2.9.1+cu130`;
the optimizer continues to use the existing `.venv`.

The immutable driver compares **every output cell** against `reference.Model`,
with absolute tolerance `1e-9` and relative tolerance `1e-4`, verifies row sums
and input immutability, and reports a bounded sample for the controller's
additional original-versus-candidate comparison. The canonical input follows
the upstream uniform[0,1) distribution, generated with a seeded GPU generator.
Small ragged, constant and wide-range inputs are supplementary correctness
cases. They are not used to report canonical performance.

CUDA-event timing excludes compilation, allocation, imports and generation;
output is preallocated and the supplied PyTorch CUDA stream must be used.
The optimizer's speedup is **versus the frozen CUDA seed**. The
launcher's final `--mode compare` invocation additionally saves a paired
CUDA-event comparison with PyTorch. That comparison includes PyTorch's normal
output allocation and is identified separately from kernel-only optimization.
This is an adapted KernelBench task experiment, not an official aggregate
KernelBench score.

NCU selects the literal `softmax_kernel` launch. The executable is a Python
launcher, so this adapter does not provide executable-based SASS extraction;
that optional evidence limitation is recorded by the profiler.

Run from the project root after sourcing `scripts/local_cuda_env.sh`:

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/memopt optimize \
  --benchmark benchmarks/manifests/kernelbench_softmax.yaml \
  --config configs/kernelbench_softmax_strategy.yaml
```

The configuration requests five rounds, high reasoning, API retries, mandatory
sanitizer checks, no overall wall-time cutoff, and the existing shared limits.
