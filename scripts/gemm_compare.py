"""Compare a finished shape-specific GEMM run with cuBLAS and torch.compile on the same shape.

Run with a Python that has PyTorch (the system python3 here), after the run is complete:
    python3 scripts/gemm_compare.py --run runs/<run>

Times, on the benchmark's performance shape:
  - baseline: round 0's binary (driver --mode time),
  - best:     the fastest correct round's binary,
  - cublas:   torch.mm(A, B, out_dtype=torch.float32) (FP16 inputs, FP32 accumulate and output: cuBLAS),
  - torch_compile: the same function under torch.compile(mode="max-autotune-no-cudagraphs").
Each is the median of --samples CUDA-event timings after --warmups launches. These are post-run measurements,
not the controller's paired timings and not part of its budget. Writes best/gemm_comparison.json.
"""
import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

import torch


def driver_ms(binary, case, warmups, samples):
    out = subprocess.run([binary, "--mode", "time", "--size", str(case["size"]), "--seed", str(case["seed"]),
                          "--warmups", str(warmups), "--samples", str(samples)],
                         capture_output=True, text=True, timeout=1800, check=True).stdout
    return statistics.median(json.loads(out.strip().splitlines()[-1])["samples_ms"])


def torch_ms(fn, a, b, warmups, samples):
    for _ in range(warmups):
        fn(a, b)
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(a, b)
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    run = args.run.resolve()
    state = json.loads((run / "internal/checkpoint.json").read_text())
    if state["status"] != "complete":
        raise SystemExit(f"{run.name}: run is {state['status']}, not complete")
    m, n, k = map(int, re.search(r"M=(\d+), N=(\d+), K=(\d+)", state["spec"]["contract"]["semantics"]).groups())
    case = state["spec"]["performance_cases"][0]
    rounds = state["rounds"]
    best = rounds[state["best"]]
    result = {"benchmark": state["spec"]["id"], "shape": {"M": m, "N": n, "K": k}, "best_round": best["round"],
              "baseline_ms": driver_ms(rounds[0]["binary"], case, args.warmups, args.samples),
              "best_ms": driver_ms(best["binary"], case, args.warmups, args.samples)}

    torch.manual_seed(0)
    a = (torch.rand(m, k, device="cuda") * 2 - 1).half()
    b = (torch.rand(k, n, device="cuda") * 2 - 1).half()
    mm = lambda x, y: torch.mm(x, y, out_dtype=torch.float32)
    result["cublas_ms"] = torch_ms(mm, a, b, args.warmups, args.samples)
    compiled = torch.compile(mm, mode="max-autotune-no-cudagraphs")
    result["torch_compile_ms"] = torch_ms(compiled, a, b, args.warmups, args.samples)
    flops = 2.0 * m * n * k
    for name in ("baseline", "best", "cublas", "torch_compile"):
        result[f"{name}_tflops"] = flops / result[f"{name}_ms"] / 1e9
    result["speedup_vs_baseline"] = result["baseline_ms"] / result["best_ms"]
    result["speedup_vs_cublas"] = result["cublas_ms"] / result["best_ms"]
    result["speedup_vs_torch_compile"] = result["torch_compile_ms"] / result["best_ms"]
    result.update(torch=torch.__version__, device=torch.cuda.get_device_name(),
                  note="Post-run medians of CUDA-event timings; inputs uniform [-1, 1].")
    (run / "best/gemm_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: (round(value, 4) if isinstance(value, float) else value)
                      for key, value in result.items() if key not in ("note",)}), flush=True)


if __name__ == "__main__":
    main()
