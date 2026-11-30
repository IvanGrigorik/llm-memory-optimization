"""CudaForge-style baseline inside the memopt harness (method: cudaforge).

The workflow of CudaForge (Zhang et al., "CudaForge: An Agent Framework with Hardware Feedback for CUDA Kernel
Optimization"; third_party/CudaForge, MIT): a Judge and a Coder, plain LLM calls without tools, memory or catalog.
Each round works on the previous round's kernel:

- if it passed, the Judge reads the kernel and CudaForge's fixed list of Nsight Compute metrics and returns exactly
  one bottleneck with one optimisation, and the Coder applies it;
- if it failed, the Judge reads the error and names one critical issue, and the Coder repairs the kernel.

One submission per round. The prompts follow CudaForge's, with its PyTorch reference replaced by this benchmark's
task description and its Python-extension output format by the benchmark's single kernel file. The checks, timing
and model are memopt's, so the result is comparable with the other methods. This is a reimplementation of the
workflow, not the original CudaForge code.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

from . import context as messages
from .agents import _message
from .artifacts import write_json
from .harness import run_command
from .profiling import Profiler

# third_party/CudaForge/run_ncu.py
METRICS = [
    "sm__cycles_active.avg",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__occupancy_limit_blocks",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
    "launch__registers_per_thread",
    "sm__inst_executed.sum",
    "sm__inst_executed_pipe_fp32.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum.per_second",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sector_hit_rate.pct",
    "l1tex__throughput.avg.pct_of_peak_sustained_active",
    "lts__t_sector_hit_rate.pct",
    "lts__throughput.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_memory_dependency_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct",
    "smsp__sass_average_branch_targets_threads_uniform.pct",
]

JUDGE_OPTIMISATION = """You are a senior CUDA performance engineer. Read the target GPU spec, the task description, the current CUDA candidate, and the Nsight Compute
metrics. Then identify **exactly one** highest-impact speed bottleneck, propose **exactly one** optimisation method and propose a
modification plan. Be surgical and metrics-driven.

Rules:
- Return **one and only one** optimisation method — the largest expected speedup.
- Prefer changes that directly address measured bottlenecks (occupancy limits,
  memory coalescing, smem bank conflicts, register pressure, long/short scoreboard
  stalls, tensor-core underutilisation, etc.).
- Keep fields brief; avoid lists of alternatives, disclaimers, or generic advice.

Output format (JSON):
```json
{
  "bottleneck": "<max 30 words>",
  "optimisation method": "<max 35 words>",
  "modification plan": "<max 35 words>"
}
```
"""

JUDGE_REPAIR = """You are a senior CUDA correctness auditor. Your job is to read a task description and a CUDA candidate and report exactly one most critical correctness issue in the CUDA code that would cause the reported error or a behavioral mismatch vs. the task. Be terse and precise.

Rules:

Return one and only one issue — the single highest-impact problem.

Prefer semantic/correctness issues over micro-optimizations or style.

If multiple issues exist, pick the one that most changes outputs.

If nothing clearly wrong is found, say it explicitly.

Keep each field brief; avoid extra commentary, lists, or alternatives.

Output format (JSON):
```json
{
  "critical_issue": "<max 20 words>",
  "why_it_matters": "<max 35 words>",
  "minimal_fix_hint": "<max 20 words>"
}
```
"""

OUTPUT_RULES = """OUTPUT RULES (STRICT)
1. Return the COMPLETE new contents of `{editable}` in ONE fenced code block (```cpp ... ```).
2. Keep the interface and the kernel name the task requires; the file must compile on its own inside the benchmark.
3. Do NOT include testing code or extra prose."""

CODER_OPTIMISE = """{hardware}

# ----------  Previously generated kernel ----------
```cpp
{code}
```

You are a CUDA-kernel optimization specialist.

Analyze the task and the kernel above and **strictly apply the following STRATEGY** to produce an improved CUDA kernel.

[TASK]
{task}

[optimization instructions]
{suggestion}

GOAL
- Improve latency and throughput on the target GPU.
- Maintain correctness within the task's tolerance.
- Preserve the interface (same inputs/outputs, shapes, dtypes).

{rules}
"""

CODER_REPAIR = """You are a senior CUDA developer.
Your job is to **FIX** the compilation or runtime errors in the kernel file shown below.

{rules}

[TASK]
{task}

ERROR LOG
{error}

OLD CODE (read-only)
```cpp
{code}
```

Main Critical Problem
{problem}
"""

_FENCE = re.compile(r"```[A-Za-z+]*[ \t]*\n(.*?)```", re.S)


def collect_metrics(profiler: Profiler, binary: str, output_dir: Path) -> dict:
    """CudaForge's metric list for the first timed case, by name."""
    ncu = shutil.which("ncu")
    if not ncu:
        raise RuntimeError("Nsight Compute (ncu) is not on PATH")
    spec = profiler.spec
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / "ncu_cudaforge.ncu-rep"
    app = profiler.harness.command(str(Path(binary).resolve()), "profile", spec["performance_cases"][0],
                                   warmups=0, samples=1)
    command = [ncu, "--metrics", ",".join(METRICS), "--kernel-name-base", "function",
               "--kernel-name", spec["kernel_name"], "--launch-skip", str(int(spec.get("profile_launch_skip", 0))),
               "--launch-count", "1", "--replay-mode", "kernel",
               "--cache-control", profiler.settings.get("cache_control", "all"),
               "--clock-control", profiler.settings.get("clock_control", "none"),
               "--export", str(report), "--force-overwrite", *app]
    profiled = profiler._launch(command, output_dir, "ncu_cudaforge_process")
    if profiled["returncode"] != 0 or profiled.get("timed_out") or not report.is_file():
        raise RuntimeError("NCU profiling failed: " + (profiled["stderr"] or profiled["stdout"])[-1500:])
    path = output_dir / "ncu_cudaforge_raw.csv"
    exported = run_command([ncu, "--import", str(report), "--csv", "--page", "raw", "--print-units", "base",
                            "--log-file", str(path)],
                           cwd=output_dir, timeout=profiler.timeout)
    if exported["returncode"] != 0 or not path.is_file():
        raise RuntimeError("NCU export failed: " + (exported["stderr"] or exported["stdout"])[-1500:])
    rows = [row for row in csv.reader(path.open(errors="replace")) if row]
    header = rows[0]
    data = [row for row in rows[1:] if len(row) == len(header) and row[header.index("ID")].strip().isdigit()]
    if not data:
        raise RuntimeError("NCU reported no kernel row")
    return {name: data[-1][header.index(name)] for name in METRICS if name in header}


def _code(text: str) -> str | None:
    """The largest fenced block of a Coder reply."""
    blocks = _FENCE.findall(text or "")
    return max(blocks, key=len).strip() + "\n" if blocks else None


def _field(text: str, key: str) -> str | None:
    match = re.search(r'"' + re.escape(key) + r'"\s*:\s*"((?:[^"\\]|\\.)*)"', text or "")
    return match.group(1).strip() if match else None


def round_cudaforge(store, state, model, harness, budget, environment, check, accept, reject):
    """One CudaForge-style round. check/accept/reject are the loop's own (_check, _accept, _reject)."""
    config, spec = state["config"], state["spec"]
    number = state["round"] + 1
    store.discard_round(number)
    work = store.work_dir(number)
    work.mkdir(parents=True)
    editable = spec["editable_paths"][0]
    last = state["rounds"][-1]
    if last.get("correct"):
        code = (Path(last["source_dir"]) / editable).read_text()
    else:
        saved = store.round_dir(last["name"]) / "kernel" / editable
        best = state["rounds"][state["best"]]
        # A failed round without code (the Coder returned none) falls back to the fastest correct kernel.
        code = saved.read_text() if saved.is_file() else (Path(best["source_dir"]) / editable).read_text()
    hardware = messages.hardware(environment, state.get("device"), config)
    task = messages.kernel(spec)
    calls = []

    def ask(agent, system, user):
        budget.model_context = {"round": number, "agent": agent}
        request = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        reply = _message(model.generate(request)).get("content") or ""
        calls.append({"agent": agent, "system": system, "user": user, "reply": reply})
        write_json(work / "cudaforge_calls.json", calls)
        return reply

    if last.get("correct"):
        try:
            metrics = json.dumps(collect_metrics(Profiler(harness, spec, config), last["binary"], work / "ncu"), indent=1)
        except Exception as error:  # Like CudaForge, the Judge then works from the code alone.
            metrics = f"(profiling failed: {str(error)[-400:]})"
        judged = ask("judge", JUDGE_OPTIMISATION,
                     f"{hardware}\n\n# Task\n{task}\n\n# CUDA candidate\n```cpp\n{code}\n```\n\n"
                     f"# Nsight Compute metrics (verbatim)\n{metrics}\n\n"
                     "Read everything and follow the Rules exactly. Return the JSON in the specified format.")
        name = _field(judged, "optimisation method") or "CudaForge optimisation"
        request = CODER_OPTIMISE.format(hardware=hardware, code=code, task=task, suggestion=judged,
                                        rules=OUTPUT_RULES.format(editable=editable))
    else:
        error = (last.get("error") or "")[-4000:]
        judged = ask("judge", JUDGE_REPAIR,
                     f"You are given:\n\nERROR_LOG:\n{error}\n\nTask (ground truth):\n\n{task}\n\n"
                     f"CUDA candidate (to audit):\n\n```cpp\n{code}\n```\n\n"
                     "Follow the Rules and produce the JSON exactly in the specified format.")
        name = "CudaForge repair"
        request = CODER_REPAIR.format(rules=OUTPUT_RULES.format(editable=editable), task=task, error=error,
                                      code=code, problem=judged)
    strategies = [re.sub(r"\s+", " ", name)[:60]]
    kernel = _code(ask("coder", None, request))
    if kernel is None:
        message = "Coder returned no code block"
        return reject(store, state, number, strategies, last["round"], judged, message)
    result = check(store, harness, state, number, 1, kernel)
    if not result["correct"]:
        return reject(store, state, number, strategies, last["round"], judged, result["correctness"]["error"],
                      kernel, 1, result["correctness"])
    return accept(store, state, harness, number, strategies, last["round"], 1, kernel, judged, result)
