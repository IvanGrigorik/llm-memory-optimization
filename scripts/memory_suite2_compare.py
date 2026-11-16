"""Compare finished memory-suite-2 runs with a PyTorch implementation of each benchmark, eager and torch.compile.

Run with a Python that has PyTorch (the system python3 here), after the runs are complete:
    python3 scripts/memory_suite2_compare.py --runs runs/*_memory_suite2_*_10rounds

The PyTorch code (forward(), make_inputs()) lives in benchmarks/memory/<name>/torch_version.py. For each benchmark
it builds inputs of the canonical (timed) shape with the driver's distributions (same structure, not bit-identical
values), then times:
  - baseline:      round 0's binary (driver --mode time), once per benchmark,
  - best:          each run's fastest correct round's binary,
  - torch_eager:   forward() from torch_version.py,
  - torch_compile: the same function under torch.compile(mode="max-autotune-no-cudagraphs").
Each is the median of --samples CUDA-event timings after --warmups calls. Before timing, every PyTorch function
is checked against an exact or float64 reference on a small shape, and eager is checked against compile on the
canonical shape. Writes best/torch_comparison.json in every run and prints one table.
"""
import argparse
import importlib.util
import json
import statistics
import subprocess
from pathlib import Path

import torch

DEV = "cuda"
PAGE, DIM, GROUP = 16, 128, 128


def load(name):
    """forward(), compiled, make_inputs(), CANONICAL and SMALL from benchmarks/memory/<name>/torch_version.py."""
    path = Path(__file__).resolve().parent.parent / "benchmarks/memory" / name / "torch_version.py"
    spec = importlib.util.spec_from_file_location(f"torch_version_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference(name, args):
    """Float64 / exact references on small shapes, written independently of the functions above."""
    if name == "spmv":
        a, x = args
        return (a.to_dense().double() @ x.double()).float()
    if name == "paged_attention":
        q, k, v, table, lens, scale = args
        b, hq, d = q.shape
        hkv = k.shape[2]
        out = torch.empty(b, hq, d, device=DEV, dtype=torch.float64)
        for i in range(b):
            L = int(lens[i])
            slots = torch.stack([table[i, t // PAGE] * PAGE + t % PAGE for t in range(L)])
            for h in range(hq):
                kk = k.view(-1, hkv, d)[slots, h // (hq // hkv)].double()
                vv = v.view(-1, hkv, d)[slots, h // (hq // hkv)].double()
                p = torch.softmax(kk @ q[i, h].double() * scale, 0)
                out[i, h] = p @ vv
        return out
    if name == "scan":
        (x,) = args
        return (torch.cumsum(x.long() & 0xFFFFFFFF, 0) & 0xFFFFFFFF).to(torch.int64)
    if name == "scatter_add":
        grad, index, rows = args
        return torch.zeros(rows, DIM, dtype=torch.float64).index_add_(0, index.cpu(), grad.cpu().double())
    if name == "w4a16_gemv":
        x, qw, s = args
        n = qw.shape[0]
        nib = torch.stack([(qw.long() >> (4 * j)) & 15 for j in range(8)], -1).reshape(n, -1)
        w = (nib - 8).double() * s.double().repeat_interleave(GROUP, 1)
        return x.double() @ w.t()


def matches(name, got, ref):
    if name == "scan":
        return torch.equal(got.long() & 0xFFFFFFFF, ref)
    if name == "paged_attention":
        return bool(((got.double() - ref).abs() <= 3e-5 + 1e-3 * ref.abs()).all())
    return torch.equal(got.double().cpu(), ref.double().cpu())  # exact by construction of the values


def torch_ms(fn, args, warmups, samples):
    for _ in range(warmups):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    return statistics.median(times)


def driver_ms(binary, case, warmups, samples):
    out = subprocess.run([binary, "--mode", "time", "--size", str(case["size"]), "--seed", str(case["seed"]),
                          "--warmups", str(warmups), "--samples", str(samples)],
                         capture_output=True, text=True, timeout=1800, check=True).stdout
    return statistics.median(json.loads(out.strip().splitlines()[-1])["samples_ms"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    by_benchmark = {}
    for run in args.runs:
        state = json.loads((run / "internal/checkpoint.json").read_text())
        if state["status"] != "complete":
            raise SystemExit(f"{run.name}: run is {state['status']}, not complete")
        by_benchmark.setdefault(state["spec"]["id"].removeprefix("memory_"), []).append((run, state))

    rows = []
    for name, runs in by_benchmark.items():
        version = load(name)
        fn, compiled = version.forward, version.compiled
        small = version.make_inputs(version.SMALL, seed=1)
        ref = reference(name, small)
        if not matches(name, fn(*small), ref):
            raise SystemExit(f"{name}: PyTorch implementation failed its reference check")
        inputs = version.make_inputs(version.CANONICAL, seed=23)
        eager_out, compiled_out = fn(*inputs), compiled(*inputs)
        if name == "paged_attention":
            agree = bool(((eager_out - compiled_out).abs() <= 3e-5 + 1e-3 * eager_out.abs()).all())
        else:
            agree = torch.equal(eager_out, compiled_out)
        del eager_out, compiled_out
        eager_ms = torch_ms(fn, inputs, args.warmups, args.samples)
        compile_ms = torch_ms(compiled, inputs, args.warmups, args.samples)
        del inputs
        torch.cuda.empty_cache()
        # The compiled reference check runs after timing: a second input shape makes torch.compile recompile with
        # dynamic sizes, which would slow the timed canonical-shape kernels.
        if not matches(name, compiled(*small), ref):
            raise SystemExit(f"{name}: torch.compile version failed its reference check")
        case = runs[0][1]["spec"]["performance_cases"][0]
        baseline_ms = driver_ms(runs[0][1]["rounds"][0]["binary"], case, args.warmups, args.samples)
        for run, state in runs:
            best = state["rounds"][state["best"]]
            best_ms = driver_ms(best["binary"], case, args.warmups, args.samples)
            result = {"benchmark": state["spec"]["id"], "shape": list(version.CANONICAL) if isinstance(version.CANONICAL, tuple) else version.CANONICAL, "best_round": best["round"],
                      "baseline_ms": baseline_ms, "best_ms": best_ms, "torch_eager_ms": eager_ms,
                      "torch_compile_ms": compile_ms, "eager_matches_compile": agree,
                      "speedup_vs_baseline": baseline_ms / best_ms, "speedup_vs_torch_eager": eager_ms / best_ms,
                      "speedup_vs_torch_compile": compile_ms / best_ms, "torch": torch.__version__,
                      "device": torch.cuda.get_device_name(),
                      "note": "Post-run medians of CUDA-event timings. PyTorch inputs follow the driver's distributions "
                              "but are not bit-identical."}
            (run / "best/torch_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
            rows.append((name, run.name, result))
            print(json.dumps({"run": run.name, **{k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()
                                                  if k not in ("note", "torch", "device")}}), flush=True)


if __name__ == "__main__":
    main()
