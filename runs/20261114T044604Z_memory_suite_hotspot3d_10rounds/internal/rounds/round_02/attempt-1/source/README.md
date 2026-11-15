# Rodinia Hotspot3D adapter

Upstream: https://github.com/yuhc/gpu-rodinia at commit `9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4`, `cuda/hotspot3D/opt1.cu`. The `hotspotOpt1` kernel body is copied without changes. The header adds the native launch interface and preserves the upstream 64x4 launch and L1 cache preference for the baseline. See LICENSE for upstream terms and attribution.

Only `kernel.cuh` is editable. The driver generates deterministic inputs and stable coefficients, checks every output against an independent double-precision CPU stencil after each of five timesteps, and validates input/power immutability. These synthetic inputs and coefficients exercise the kernel; this is not the original file-driven thermal application or its end-to-end runtime.

The only supported shape is **512x512x8**, matching the upstream `cuda/hotspot3D/run` script. Pass `--size 512`; any other size is rejected before GPU allocation. Correctness cases use four input seeds on this same shape; held-out checks vary seeds without changing the shape. Timing and profiling each use the same fixed shape. Three float32 GPU arrays occupy 24 MiB.

The immutable manifest fixes `atol=2e-5`, `rtol=2e-6` before optimization. Both check and verify modes validate all 2,097,152 cells after each of five timesteps against the independent CPU reference. Check mode additionally emits 2,048 evenly spaced final output values for comparison with the immutable original, keeping stdout below the controller's capture limit. The correct flag covers all cells, including values outside that sample. Verify mode emits only the all-cell validation summary.

Time mode measures single stencil steps with CUDA events and warm immutable inputs. Allocation, host transfers, reference calculations and warmups are outside event intervals. Profile mode launches the target once. The original host wrapper is replaced, including its output-buffer selection after pointer swapping; kernel mathematics are unchanged.

```bash
source scripts/local_cuda_env.sh
CUDA_VISIBLE_DEVICES=1 .venv/bin/memopt optimize \
  --benchmark benchmarks/manifests/rodinia_hotspot3d.yaml \
  --config configs/hotspot3d_strategy.yaml --cuda-arch sm_89
```

To independently verify a built baseline or candidate, run its executable with `--mode verify --size 512 --seed 23`. This checks every cell on the sole supported shape, outside timing.

The upstream run script also specifies 100 simulation timesteps and file-based inputs. This adapter fixes the shape to that script's dimensions; it continues to use synthetic inputs/coefficients, five-timestep correctness checks and single-timestep timing. Existing saved runs retain their original frozen workloads and are not changed by this update.
