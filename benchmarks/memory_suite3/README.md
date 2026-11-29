# Memory suite 3: memory-bound kernels with headroom

For Next Step 2 of the mid-project deck ("harder memory-bound kernels"). Four of the five memory-suite-2 kernels already end at 80–100% of DRAM bandwidth, so there is little room left to separate methods. These benchmarks were picked because the naive baseline *and* the library version should be well below the roofline, because of irregular access, missed reuse, or working sets far above the 96 MB L2.

Everything follows the existing memory-suite-2 layout, with the same driver conventions as `benchmarks/memory/spmv/driver.cu`:

- an immutable `driver.cu` with a fixed shape table selected by `--size`;
- seeded inputs;
- an independent CPU reference;
- `check`, `time` and `profile` modes;
- a 2048-value output sample;
- an editable naive `kernel.cuh` (round 0) and a `torch_version.py`.

## Install

Copy the folders into the repo root. Nothing existing is overwritten:

```
benchmarks/memory/{spmv_patterns,spmm,stencil3d,embedding_bag}/   driver.cu, kernel.cuh, torch_version.py
benchmarks/manifests/memory_{spmv_patterns,spmv_banded,spmv_uniform,spmv_road,spmm,stencil3d,embedding_bag}.yaml
configs/memory_suite3/{two_agent,single_agent,single_agent_no_catalog}/<name>.yaml      (DeepSeek)
configs/memory_suite3/haiku/{two_agent,single_agent,single_agent_no_catalog}/<name>.yaml (Haiku 5.5)
scripts/memory_suite3_reference_patch.py   branches to paste into scripts/memory_suite2_compare.py
```

## The benchmarks

| Manifest | Operation | Timed shape | Why there should be headroom | Library baseline (`torch_version.py`) |
|---|---|---|---|---|
| `memory_spmv_patterns` | CSR SpMV (same interface as `spmv`) | **4 patterns**, geomean: power-law 16M rows; banded 4M rows (32/row, ±64); uniform 8M rows (0–32/row); road-like 32M rows (2–5/row, ±4096) | x-gather locality and row imbalance depend on structure; current SpMV runs plateau at ~2× and ~50% DRAM | cuSPARSE (`csr @ x`) |
| `memory_spmv_banded` / `_uniform` / `_road` | Same driver, **one pattern each** | As above | Per-pattern specialization: do agents pick different strategies per structure? | cuSPARSE |
| `memory_spmm` | CSR × dense (GNN aggregation) | 2M × 2M, ~16M nnz (power-law, ≤4096/row), n = 64 | Each gathered B row is reused across 64 columns: vectorization, warp-per-row, reuse of A loads | cuSPARSE SpMM (`csr @ B`) |
| `memory_stencil3d` | 7-point Jacobi, **8 sweeps**, fixed boundary | 512³ float32 (512 MiB/grid) | One sweep per pass streams 1 GiB; **temporal blocking** (several sweeps per tile) can beat the one-sweep DRAM bound | PyTorch slicing, eager and `torch.compile` |
| `memory_embedding_bag` | EmbeddingBag, sum pooling | 4M × 128 table (2 GiB), 131072 bags of 0–63 Zipf indices | Random row gathers; ~30% of lookups hit the hottest 1% of rows (L2/shared caching, coalesced row reads) | `F.embedding_bag(mode="sum")` |

All exact-checked benchmarks use values chosen so float32 sums are exact in any order: SpMV, SpMM and EmbeddingBag are compared bit-exactly. The stencil is compared with a float64 reference at atol = rtol = 1e-5.

## Run

```bash
# Quick headroom check first: baseline vs library, % of 960 GB/s
python3 benchmarks/memory/spmv_patterns/torch_version.py      # cuSPARSE on all four patterns
python3 benchmarks/memory/{spmm,stencil3d,embedding_bag}/torch_version.py

# 10-round runs, the same runner as memory suite 2
SUITE=memory_suite2 CONFIG_ROOT=configs/memory_suite3 SHAPES="spmv_patterns spmm stencil3d embedding_bag" scripts/run_gemm_shapes.sh 0
SUITE=memory_suite2 CONFIG_ROOT=configs/memory_suite3/haiku LABEL=_haiku SHAPES="spmv_patterns spmm stencil3d embedding_bag" scripts/run_gemm_shapes.sh 1
# Per-pattern SpMV specialization study
SUITE=memory_suite2 CONFIG_ROOT=configs/memory_suite3 SHAPES="spmv_banded spmv_uniform spmv_road" scripts/run_gemm_shapes.sh 0
```

(`SUITE=memory_suite2` only selects the `memory_<name>.yaml` manifest prefix in `run_gemm_shapes.sh`.)

Suggestion: keep only benchmarks whose **library version is below ~60–70% of 960 GB/s**. Otherwise they hit the same "already at the limit" problem.

## Testing done, and what to check on the GPU

- **What was tested:** every driver and baseline kernel was compiled with g++ against a CPU emulation shim, and **all correctness cases except the large timed ones pass**. A deliberately broken kernel is correctly reported as `correct: false`. The manifests parse and match the `BenchmarkSpec` schema fields.
- **Not yet done:** these files have **not yet been compiled with nvcc or run on a GPU**, since there was no GPU here. Please run `memopt baseline --benchmark benchmarks/manifests/memory_<name>.yaml --cuda-arch sm_89` for each first.
- **Sanitizer:** memcheck runs on every correctness case, including the large timed shapes, as in `spmv`. If that exceeds `timeouts.check: 600`, drop the large cases from `correctness_cases`; they stay in `performance_cases`.
- **Memory:** host RAM use in check mode is roughly 2× the device data. EmbeddingBag needs about 5 GB host (2 GiB table, plus its download for the unchanged-input check).

## Narrative focus: SpMV

All 8 existing SpMV runs plateau at about 2.0–2.2× over the naive kernel and about 50% of DRAM bandwidth, regardless of method or model:

- **The limit:** about 30% useful bytes per sector after round 1. Random `x[col]` gathers fetch 32-byte sectors to use 4 bytes.
- **What the agents fix:** the matrix stream, not the x gathers.

`spmv_patterns` tests whether that limit moves with structure (banded vs random vs road vs power-law), and whether agents adapt their strategy to it. This was Prof. Pingali's suggestion.

## Optional real-world inputs (references)

To swap synthetic matrices for real ones later, the classic SpMV test set from Williams et al. (SC 2007) on the SuiteSparse Matrix Collection (https://sparse.tamu.edu) covers the same range:

- **Banded / FEM:** `cant`, `consph`, `shipsec1`, `pwtk`
- **Protein:** `pdb1HYS`
- **Circuit:** `scircuit`
- **Web / power-law:** `webbase-1M`
- **Road:** `roadNet-CA` (SNAP)

This needs a Matrix Market loader in the driver. Other library baselines worth citing:

- **FlashInfer** `fused_add_rmsnorm` for an add + RMSNorm fusion benchmark
- **Liger Kernel**'s fused cross-entropy for a large-vocabulary loss benchmark

Course rule: cite any external code or data used, and confirm with staff before building on it.
