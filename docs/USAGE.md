# memopt: setup, running and configuration

This is the engineering guide: how to install, run and configure memopt, and how the run folders are laid out. For the architecture and results, see the [README](../README.md).

CS395T (Fall 2026) term project — Group 7: Ivan Grigorik, Thribhuvan Rapolu, Shreyas Chandgothia.

## Paper

- **Overleaf (main editing copy):** https://www.overleaf.com/project/6ac553491cde93bdfa556415 (access by invitation)

## memopt

`memopt` is a CLI that optimizes a CUDA kernel in rounds with LLM agents:

- **Finder** picks a base round and memory-optimization strategies from a catalog.
- **Fixer** rewrites that round's kernel.
- **The controller** (Python, no LLM) builds, checks and times the kernel against the original, and asks Fixer for repairs when the checks fail.

A single-agent method runs the same loop as one conversation, with or without the catalog.

## View the results

`runs/` has the saved experiments: the memory suite and GEMM shape runs below. You can browse them without a GPU or API key:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
memopt serve --runs runs --port 8765
```

Open http://127.0.0.1:8765. On a remote machine, forward the port first (`ssh -L 8765:127.0.0.1:8765 <host>`).

For each run, the site shows:
- every round's kernel, profile, summary and results;
- the agents' full conversations;
- a speedup chart across rounds;
- a diff between any two rounds.

## Setup

Python 3.11/3.12, `nvcc`, an NVIDIA GPU, `ncu` (profiler-guided mode) and Compute Sanitizer (unless `sanitizer: "off"`). `nsys` is optional.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.lock && python -m pip install -e '.[dev]'
memopt doctor
source scripts/local_cuda_env.sh   # this host's CUDA, Nsight Compute and sanitizer (in .venv and .cuda/)
```

**Models.** The default is DeepInfra `deepseek-ai/DeepSeek-V4.1-Flash-1017`, which reads `DEEPINFRA_API_KEY`. Claude models use the `anthropic/` prefix:

```yaml
model:
  model_id: anthropic/claude-haiku-5-5
  api_key_env: ANTHROPIC_API_KEY
  reasoning_effort: high            # sent as output_config.effort
  input_cost_per_million: 0.10
  output_cost_per_million: 0.50
```

Keys go in `.env` or the environment, never in YAML. `.env` does not override exported variables, so an empty exported `ANTHROPIC_API_KEY` hides the one in `.env`; launch with `env -u ANTHROPIC_API_KEY` in that case.

**Architecture.** The default is `sm_80`. On the RTX 6000 Ada, pass `--cuda-arch sm_89` or set `cuda_arch: sm_89`.

## Run

```bash
memopt baseline --benchmark benchmarks/manifests/vector_add.yaml --cuda-arch sm_89
memopt optimize --benchmark benchmarks/manifests/vector_add.yaml --config configs/default.yaml --cuda-arch sm_89
memopt optimize --resume runs/<run>
memopt report   --run runs/<run>
memopt serve    --runs runs --port 8765     # run viewer at http://127.0.0.1:8765
```

- `--mode source_only` runs without profiles.
- Pick the GPU with `CUDA_VISIBLE_DEVICES`. Each user can run one job per GPU at a time (lock `/tmp/memopt-gpu-<uid>-<gpus>.lock`); different GPUs can run in parallel.
- `configs/local_smoke.yaml` is a short two-round run.
- Agents run locally. Only generated text comes back from the model API; compiling, timing and profiling run on the local GPU.

## How a round works

Round 0 is the original kernel: the controller builds, checks, times and profiles it. Each later round uses a fresh Finder and a fresh Fixer, which see earlier rounds only through their task message and their tools.

1. **Finder** answers `{"base_round": N, "strategies": [...]}`. The base must be a correct round, and the strategies must be exact catalog names.
2. **Fixer** answers `{"kernel": "<whole kernel.cuh>", "summary": "..."}`. Agents never edit files.
3. **The controller** writes the kernel into a copy of the original source and checks it, stopping at the first failure:
   1. the literal kernel name is present;
   2. it builds;
   3. the correctness cases match the original;
   4. held-out inputs (seed + 100003) match;
   5. compute-sanitizer passes.

   After a failure, Fixer gets the error, without the failing inputs, and repairs the kernel in the same conversation, up to `limits.max_repairs` times (default 3).
4. **A correct kernel** is timed right after round 0, which is re-timed every round: each kernel gets 2 untimed warm-ups, then 20 timed runs. `results.json` reports the median, min and max of both. The speedup is round 0's median over the new kernel's median, combined across performance cases with a geometric mean. With `timing.batches` above 1, the two kernels alternate order in several batches. The kernel is then profiled. The fastest correct round becomes `best/`, and failed rounds are kept but can't be used as a base.

| Agent | Tools (each takes a round number; 0 is the original) |
|---|---|
| Finder | `read_kernel`, `read_profile` (not in source-only mode), `read_summary` |
| Fixer | `read_kernel` |

The controller validates each JSON answer and sends any problem back as feedback, within `agent_steps`. Profiles are Nsight Compute captures of 37 metrics (`DEFAULT_METRICS` in `src/memopt/profiling.py`) covering:
- throughput and coalescing;
- vectorization and cache reuse;
- shared memory, occupancy and stalls;
- atomics and the tensor pipe;
- spills, `cp.async` and FP64.

`read_profile` adds derived ratios and lists any unsupported metrics under `missing`.

### Single agent

`method: single_agent` runs one conversation for the whole run, with one tool, `submit_kernel(kernel, summary, strategies)`.
- **Checks:** each submission gets the same checks as a Fixer answer.
- **Tool result:** a correct submission returns its time, speedup and profile; a failed one returns the error.
- **Failed rounds:** a round fails after `1 + max_repairs` failures in a row.
- **Rejected without using an attempt:** unknown strategies, an empty field, or a resubmitted kernel.
- **Model turns:** `agent_steps.single_agent` (150) caps them for the whole conversation.
- **Resume:** starts a new conversation from the rounds table and the fastest kernel.

### RLM agents

`rlm.enabled: true` (with `method: two_agent`) runs Finder and Fixer as RLM agents (`src/RLM_Agent_Core`, wired in `src/memopt/rlm.py`). Full explanation: [docs/rlm_two_agent.md](rlm_two_agent.md). Rounds, checks, repairs, timing and the round folders stay the same. What changes is how each agent works:
- **One model tool, `ipython`:** the agent runs Python in a persistent IPython kernel. Host tools are `await` functions inside it: Finder has `read_kernel`, `read_summary` and, in profiled runs, `profile_kernel`; Fixer has `read_kernel`, which returns the plain file so it can edit it in Python.
- **Answers:** the agent writes `answer.json` in its workspace. It must match a per-round JSON Schema (Finder: a correct `base_round` and catalog strategies), then passes the usual controller checks. Fixer repairs continue in the same kernel, so its variables survive.
- **Profiling on demand:** `profile_kernel(round)` runs `ncu --set full --import-source yes` on a correct round and saves `rounds/<round>/profile/profile.json`, with every raw metric (~1,700), the section values, Nsight Compute's rule findings and per-line CUDA/SASS counters. Finder gets a copy in its workspace and loads it with `json.load`. Repeat calls reuse the file. Correct rounds are no longer profiled automatically; round 0 still gets the summary profile, which supplies the hardware figures.
- **Sandbox:** each kernel runs under Landlock and seccomp. It can read only system libraries and its own interpreter, can write only its workspace (`internal/rounds/round_NN/<role>_workspace/`), has no network and inherits none of the host's environment variables, so no API keys.
- **Kernel interpreter:** `rlm.kernel_python` (default `.rlm-kernel/bin/python`) must be a separate venv with only `ipykernel` and `dill`, so the agent cannot run compilers or profilers from `.venv`. Create it with `scripts/setup_rlm_kernel.sh`. memopt itself needs `pip install -e '.[rlm]'`.
- **Limits:** `agent_steps.finder`/`.fixer` is the hard turn limit per call; at 80% the agent is asked to finish. All model calls go through memopt's budget. `rlm.context_window` (128000) sets when older turns are summarized.
- **Single agent:** with `method: single_agent`, one RLM agent runs the whole run. It calls `await submit_kernel(kernel, summary, strategies)`, `read_kernel`, `read_summary` and `profile_kernel` inside IPython; rounds open and close as in the non-RLM single agent. `agent_steps.single_agent` is the turn limit for the whole run. Prompt: `single_agent/system_rlm.md`. Example: `configs/w4a16_gemm_rlm/single_agent.yaml`.
- **Traces:** `finder_trace.json`/`fixer_trace.json` in the usual format (`"engine": "rlm"`); the core's own event log is in each workspace's `attempt_artifacts/`.

### Strategy catalog

`strategy_guidance.source` (default `memory_optimization_strategy.json`) is a JSON object keyed by strategy name, each with `"profiling signature"` and `"fix"`. It goes into every system prompt.

`show_catalog: false`, which needs `method: single_agent`, is the no-catalog ablation:
- the prompt is `single_agent/system_no_catalog.md`;
- the agent names 1–4 strategies itself.

Each run freezes the catalog and prompts in `internal/`, and resume uses those copies.

## Configuration

Defaults are in `src/memopt/default.yaml`.

| Setting | Default | Notes |
|---|---|---|
| `method` | `two_agent` | or `single_agent` |
| `rlm.enabled` | `false` | `true`: RLM agents ([RLM agents](#rlm-agents)). With `two_agent`, Finder and Fixer; with `single_agent` (catalog shown), one agent that calls `submit_kernel` from IPython |
| `mode` | `profiler_guided` | or `source_only` |
| `strategy_guidance.show_catalog` | `true` | `false` only with `single_agent` |
| `model.reasoning_effort` | `high` | `none`/`low`/`medium`/`high`/`null` |
| `model.stream` / `model.timeout` | `true` / `120` | with streaming, the timeout is seconds without new data |
| `model.retries.max_attempts` | `3` | retries timeouts, 408, 429 and 5xx; waits 1 s, then 3 s, or `Retry-After` |
| `cuda_arch` / `sanitizer` | `sm_80` / `required` | `sanitizer: "off"` must be quoted |
| `timing` | `warmups: 2`, `batches: 1`, `samples_per_batch: 20` | per kernel and batch; runs before 2026-11-27 used 10 / 5 / 20 |
| `agent_steps.finder` / `.fixer` / `.single_agent` | `50` / `50` / `150` | model responses per call (Fixer: per repair) |
| `limits.max_rounds` / `.max_repairs` | `5` / `3` | rounds after round 0 |
| `limits.max_llm_calls` / `.max_gpu_invocations` | `100000` / `500` | shared across agents, retries and rounds |
| `limits.max_wall_minutes` / `.max_cost_usd` | `30` / `20` | `null` disables the wall limit |

- **Usage tracking:** every response writes an `llm_response` event to `internal/events.jsonl`, with input, output and reasoning tokens. Failed requests and retries write `llm_request_failed` and `llm_retry`.
- **Cost:** estimated from configured prices, with cached input charged at the uncached rate. The cap is checked after each response, so the last request can cross it.

## Experiment suites

Each suite compares three methods with 10 rounds per run:
- two agents with the catalog;
- a single agent with the catalog;
- a single agent without the catalog.

### Memory suite

Transpose, GEMM 4096³, histogram, Hotspot3D and LayerNorm, which together cover all nine catalog strategies ([details](../benchmarks/memory/README.md)).

```bash
scripts/run_memory_suite.sh 1
scripts/run_memory_suite_single_agent.sh 1
CONFIGS=configs/memory_suite_single_agent_no_catalog LABEL=single_agent_no_catalog scripts/run_memory_suite_single_agent.sh 1
```

Best speedup vs round 0, DeepSeek-V4.1-Flash, RTX 6000 Ada:

| Benchmark | Two agents | Single + catalog | Single, no catalog |
|---|---|---|---|
| Transpose | 2.18× | 2.27× | 2.24× |
| GEMM 4096³ | 5.30× | 5.73× | 5.25× |
| Histogram | 30.13× | 30.11× | 30.33× |
| Hotspot3D | 1.18× | 1.25× | 1.13× |
| LayerNorm | 8.13× | 9.94× | 10.27× |
| Calls / cost (all five) | 400 / $1.55 | 64 / $0.91 | 71 / $0.84 |

Hotspot3D's baseline is already near the DRAM limit, and its 9 µs launch fits in L2.

### Shape-specific GEMM suite

FP16 × FP16 → FP32, with the shape fixed at compile time:

| Name | M × N × K | Regime |
|---|---|---|
| `square_16k` | 16384 × 16384 × 16384 | compute-heavy |
| `mlp_prefill` | 8192 × 28672 × 8192 | LLM MLP at prefill |
| `decode_m32` | 32 × 28672 × 8192 | weight traffic dominates |
| `splitk_k256k` | 1024 × 1024 × 262144 | very long reduction |
| `wide_k256` | 32768 × 32768 × 256 | 4 GiB output |

- **Generation:** `python3 scripts/make_gemm_shapes.py` writes `benchmarks/memory/gemm_shapes/<name>/` and `benchmarks/manifests/gemm_<name>.yaml` from the templates.
- **Baseline:** a generic WMMA kernel with a 64×64×16 tile, one shared-memory stage and scalar loads.
- **Correctness:**
  - 10 hidden random A, B pairs: 5 manifest seeds plus 5 held-out ones. The distributions are uniform ±1, uniform [0, 1], uniform ±64 and sparse.
  - Every output is checked against a GPU reference that sums exact FP16 products in double, and 1024 outputs against a CPU double sum.
  - The tolerance grows with K to allow for tensor-core FP32 accumulation.
  - The sanitizer is off, because racecheck takes hours at these sizes.
- **Comparison:** after each run, `python3 scripts/gemm_compare.py --run <run>` (system Python with PyTorch) writes `best/gemm_comparison.json`. It holds 30-sample medians and TFLOPS for:
  - the baseline;
  - the best round;
  - cuBLAS (`torch.mm(..., out_dtype=torch.float32)`);
  - `torch.compile(mode="max-autotune-no-cudagraphs")`.

```bash
scripts/run_gemm_shapes.sh 1    # 5 shapes x 3 methods on GPU 1
CONFIG_ROOT=configs/gemm_shapes/haiku LABEL=_haiku SHAPES="mlp_prefill wide_k256" scripts/run_gemm_shapes.sh 0
```

- **Configs:** `<CONFIG_ROOT>/<method>/<shape>.yaml`. `configs/gemm_shapes/` is DeepSeek, `configs/gemm_shapes/haiku/` is Claude Haiku 5.5.
- **Narrowing a run:** `SHAPES` and `METHODS` select a subset.

`square_16k` results. cuBLAS and torch.compile both reach about 81 TFLOPS here, and the baseline about 22.

| Model, method | vs baseline | vs cuBLAS | vs torch.compile | TFLOPS |
|---|---|---|---|---|
| DeepSeek, two agents | 4.89× | 1.35× | 1.36× | 108 |
| DeepSeek, single + catalog | 5.14× | 1.43× | 1.43× | 115 |
| DeepSeek, single, no catalog | 4.16× | 1.16× | 1.15× | 92 |
| Haiku 5.5, two agents | 5.44× | 1.50× | 1.50× | 121 |

These are comparisons with cuBLAS's FP32-output path; its FP16-output kernels may be faster.

### Memory suite 2

Five memory-bound kernels, each with a naive CUDA baseline and a PyTorch version (`torch_version.py`, eager and `torch.compile`). Drivers are in `benchmarks/memory/<name>/` and manifests in `benchmarks/manifests/memory_<name>.yaml`.

| Name | Timed shape | Baseline |
|---|---|---|
| `spmv` | CSR 16M × 16M, ~136M nonzeros, power-law rows | one thread per row |
| `paged_attention` | decode, batch 64, 32 / 8 heads, dim 128, 16-token pages, lengths 1–16k | one block per head, re-reads KV per query head |
| `scan` | inclusive uint32 prefix sum, 2^28 values | textbook Blelloch, 3 passes |
| `scatter_add` | 4M × 128 floats into 1M rows, Zipf indices | one float `atomicAdd` per element |
| `w4a16_gemv` | m=4, n=57344, k=16384, int4 weights, group 128 | one thread per output |

- **Correctness:** every output against a CPU reference. Inputs are chosen so float32 sums are exact, so all but paged attention are checked bit-exactly. There are 5 edge cases per benchmark, the sanitizer is on, and held-out seeds are used.
- **Comparison:** `python3 scripts/memory_suite2_compare.py --runs runs/*_memory_suite2_*_10rounds` writes `best/torch_comparison.json`. It re-times the baseline, the best round and both PyTorch versions (30-sample medians).

```bash
SUITE=memory_suite2 CONFIG_ROOT=configs/memory_suite2 scripts/run_gemm_shapes.sh 0                     # DeepSeek
SUITE=memory_suite2 CONFIG_ROOT=configs/memory_suite2/haiku LABEL=_haiku scripts/run_gemm_shapes.sh 1  # Haiku 5.5
# No-profiling ablation: single agent, no catalog, mode: source_only (no Nsight Compute; the agent sees only source,
# check results and timings; prompt single_agent/system_no_catalog_no_profile.md)
SUITE=memory_suite2 CONFIG_ROOT=configs/memory_suite2 METHODS=single_agent_no_catalog_no_profile scripts/run_gemm_shapes.sh 1
```

Best round, RTX 6000 Ada. "vs baseline" is the controller's paired timing. The torch columns use the post-run re-timing (up to ~10% different), so they don't divide exactly.

| Benchmark | Model | vs baseline: Two agents | Single + catalog | Single, no catalog | Single, no catalog, no profiling | vs torch.compile: Two agents | Single + catalog | Single, no catalog | Single, no catalog, no profiling | vs eager: Two agents | Single + catalog | Single, no catalog | Single, no catalog, no profiling |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4a16_gemv | DeepSeek | 18.80× | 18.95× | 18.62× | 19.35× | 9.12× | 9.14× | 8.96× | 9.34× | 75.95× | 76.10× | 74.59× | 77.58× |
| | Haiku | 18.91× | 18.30× | 19.18× | 18.91× | 9.24× | 8.82× | 9.26× | 9.17× | 76.96× | 73.49× | 77.11× | 76.17× |
| paged_attention | DeepSeek | 3.94× | 4.24× | 4.14× | 4.14× | 8.53× | 8.59× | 8.55× | 8.58× | 18.30× | 18.42× | 18.35× | 18.33× |
| | Haiku | 4.21× | 4.56× | 4.35× | 4.36× | 8.45× | 8.81× | 8.44× | 8.61× | 18.12× | 18.91× | 18.11× | 18.39× |
| scan | DeepSeek | 2.18× | 2.23× | 2.23× | 2.16× | 0.95× | 0.97× | 0.97× | 1.00× | 1.00× | 1.02× | 1.02× | 0.99× |
| | Haiku | 2.27× | 2.28× | 2.27× | 1.89× | 0.99× | 0.96× | 0.99× | 0.87× | 1.04× | 1.02× | 1.04× | 0.86× |
| spmv | DeepSeek | 2.21× | 2.06× | 2.00× | 1.96× | 1.05× | 0.98× | 0.97× | 0.93× | 1.05× | 0.98× | 0.96× | 0.93× |
| | Haiku | 2.00× | 2.01× | 2.05× | 2.46× | 0.95× | 0.96× | 0.99× | 1.18× | 0.95× | 0.96× | 0.99× | 1.18× |
| scatter_add | DeepSeek | 1.26× | 1.29× | 1.32× | 1.35× | 1.26× | 1.29× | 1.30× | 1.31× | 3.31× | 3.40× | 3.42× | 3.39× |
| | Haiku | 1.37× | 1.41× | 1.37× | 1.31× | 1.37× | 1.42× | 1.31× | 1.33× | 3.62× | 3.74× | 3.46× | 3.44× |

| Benchmark | PyTorch version | eager (ms) | torch.compile (ms) |
|---|---|---|---|
| w4a16_gemv | unpack int4 to FP16, `torch.mm` with FP32 output | 41.69 | 5.01 |
| paged_attention | gather K/V through the block table, pad, FP32 masked softmax | 47.90 | 22.33 |
| scan | `torch.cumsum(dtype=int32)` (CUB) | 2.69 | 2.54 |
| spmv | CSR tensor `@ x` (cuSPARSE) | 3.00 | 3.01 |
| scatter_add | `zeros().index_add_()` | 12.57 | 4.77 |

The methods are within a few percent of each other everywhere. Four of the five end near the DRAM limit: paged attention ~100%, GEMV 93%, scan 87%, scatter-add ~80%.

Without profiling (single agent, no catalog, all 100 rounds correct), DeepSeek stays within 4% of its profiled run on every benchmark. Haiku stays within 4% on three, loses 17% on scan (1.89× vs 2.27×, below `torch.cumsum`) and gains 20% on spmv (2.46×, the only result that beats cuSPARSE, 1.18×). With one run per cell, the spmv gain may be noise; profiling helps little on these kernels.

## Other benchmarks

KernelBench level-1 adapters at their original shapes, each with a PyTorch reference checker in `.venv-kernelbench`:

| Adapter | Task | Shape | What it exercises |
|---|---|---|---|
| [Softmax](../benchmarks/kernelbench/softmax/README.md) | 23 | 4096 × 393216 | – |
| [LayerNorm](../benchmarks/kernelbench/layernorm/README.md) | 40 | 16 rows of 4194304 | splitting rows across blocks |
| [RMSNorm](../benchmarks/kernelbench/rmsnorm/README.md) | 36 | 112×64×512×512 | strided reduction |

Use `benchmarks/manifests/kernelbench_<name>.yaml` with `configs/kernelbench_<name>_strategy.yaml`. `python scripts/kernelbench_compare.py --run <run>` saves PyTorch comparisons under `best/`.

### Adding a benchmark

Copy `benchmarks/manifests/vector_add.yaml`. A manifest lists:
- an immutable source directory and its editable files;
- the build and run argument lists, with `{source_dir}`, `{binary}`, `{cuda_arch}`, `{mode}`, `{size}`, `{seed}`, `{warmups}` and `{samples}`, run without a shell;
- the cases, tolerances, kernel name and contract.

The driver prints one JSON object:

| Mode | Output |
|---|---|
| `check` | `{"outputs": [...], "correct": true}`. Outputs are compared with the original within the manifest tolerances; `correct: false` reports the driver's own check failing. |
| `time` | `{"samples_ms": [...]}`, exactly the requested count, from CUDA events |
| `profile` | `{"profile_launches": 1}`; Nsight captures it externally |

## Run folders

A run is named `<timestamp>_<benchmark>_<model>_<id>` by default, or by `--output`.

```text
runs/<run>/
├── summary.md                      # Start here: rounds, best round, cost
├── run.yaml                        # Frozen benchmark, configuration and hardware
├── rounds/
│   ├── round_00_baseline/          # The original kernel
│   └── round_01_uncoalesced-access+missing-reuse/
│       ├── kernel/kernel.cuh       # Kernel code (editable files only)
│       ├── profile/                # NCU profile (correct rounds, profiler-guided runs)
│       ├── summary.md              # Fixer's summary
│       └── results.json            # Correctness and performance
├── best/
│   ├── source/                     # Full source of the fastest correct round
│   ├── changes.diff                # Its changes against round 0
│   ├── round.txt                   # Which round it is
│   ├── gemm_comparison.json        # GEMM suite only: vs cuBLAS / torch.compile
│   └── torch_comparison.json       # Memory suite 2 only: vs PyTorch eager / torch.compile
└── internal/
    ├── checkpoint.json             # Resume state and consumed budgets
    ├── events.jsonl                # llm_response, llm_request_failed, llm_retry, round events
    ├── environment.json            # Tool and GPU versions
    ├── rounds/round_01/
    │   ├── finder_trace.json       # Two agents: full Finder conversation
    │   ├── fixer_trace.json        #   and Fixer conversation, repairs included
    │   ├── single_agent_trace.json # Single agent: this round's part of the conversation
    │   ├── timings.json            # Paired timing samples vs round 0
    │   └── attempt-N/              # Each submission: source/, build/, build.json, check.json,
    │                               #   correctness.json, heldout.json, sanitizer.json
    ├── single_agent/session_NN.json  # Single agent: the whole conversation
    ├── strategy_catalog.json       # Frozen catalog
    ├── strategy_guidance.json      # Catalog and prompt hashes
    └── prompts/                    # Frozen prompts (finder/, fixer/, single_agent/)
```

- **Round folders:** strategy names are lowercased, with other characters turned into `-`, and joined by `+`. `round_<id>_no-selection` means Finder made no valid choice.
- **`results.json`:** holds `correct`, each check stage and the last error, `performance` (ms, round-0 ms, speedup), `attempts`, the base round and the strategies.
- **Resume:** continues after the last finished round, discarding an unfinished one.
- **Viewer:** shows each round's kernel, profile, summary, results and agent transcripts, plus an evaluations chart and a kernel diff view.
- **Isolation:** generated programs run in bounded subprocesses without model credentials. This is not a sandbox for hostile code.

## TODO

- [ ] Run formal verification on generated kernels.
- [ ] Add RLM support, with complete profiling feedback instead of the summarized profile.

## Tests and provenance

```bash
.venv/bin/python -m pytest
```

The tests are CPU-only, using a mocked model and a fake GPU harness, so they make no paid calls.

Prompts are in [src/memopt/memopt_prompts](../src/memopt/memopt_prompts/README.md). They are adapted from CudaForge (MIT, pinned in [third_party/sources.lock.json](../third_party/sources.lock.json)).
