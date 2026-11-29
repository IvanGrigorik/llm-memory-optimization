"""Paired timing against the baseline, and the run's summary.md."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .artifacts import ArtifactStore, write_json


def speedups(measurements: dict) -> dict:
    """Median baseline time over median candidate time, per case and combined.

    Each case also reports the min and max of both kernels' timed runs.
    """
    ratios = {}
    for case, record in measurements.items():
        baseline = np.asarray(record["baseline"], dtype=float)
        candidate = np.asarray(record["candidate"], dtype=float)
        if baseline.shape != candidate.shape or baseline.ndim != 2 or baseline.shape[0] < 1 or baseline.shape[1] < 1:
            raise ValueError("Expected matching timing batches")
        if not np.all(np.isfinite(baseline) & np.isfinite(candidate) & (baseline > 0) & (candidate > 0)):
            raise ValueError("Invalid nonpositive/nonfinite timings")
        ratios[case] = {"ms": float(np.median(candidate)), "min_ms": float(candidate.min()),
                        "max_ms": float(candidate.max()), "baseline_ms": float(np.median(baseline)),
                        "baseline_min_ms": float(baseline.min()), "baseline_max_ms": float(baseline.max()),
                        "speedup_vs_baseline": float(np.median(baseline) / np.median(candidate))}
    if not ratios:
        raise ValueError("No performance cases")
    combined = math.exp(sum(math.log(r["speedup_vs_baseline"]) for r in ratios.values()) / len(ratios))
    first = next(iter(ratios))
    summary = {key: value for key, value in ratios[first].items() if key != "speedup_vs_baseline"}
    return {"case": first, **summary, "speedup_vs_baseline": combined, "cases": ratios}


def measure(harness, baseline: str, candidate: str, spec: dict, config: dict, path: Path) -> dict:
    """Time the baseline, then the candidate (alternating with more batches); save raw samples."""
    timings = config["timing"]
    measurements = {}
    for case in spec["performance_cases"]:
        record = {"baseline": [], "candidate": []}
        measurements[case["id"]] = record
        for batch in range(timings["batches"]):
            order = [("baseline", baseline), ("candidate", candidate)]
            if batch % 2:
                order.reverse()
            for name, binary in order:
                result = harness.time(binary, case, timings["warmups"], timings["samples_per_batch"])
                if result["status"] != "passed":
                    raise RuntimeError(f"Timing failed: {result.get('message', result)}")
                record[name].append(result["samples_ms"])
            write_json(path, measurements)
    return speedups(measurements)


def report(run: Path) -> str:
    store = ArtifactStore(run)
    state = store.load_state()
    rounds = state.get("rounds") or []
    best = rounds[state["best"]] if rounds else None
    text = ["# Optimization result", "",
            f"Benchmark: {state.get('spec', {}).get('id', 'unknown')}",
            f"Status: {state['status']}", f"Reason: {state.get('reason', '')[:250]}",
            f"Mode: {state['config']['mode']}",
            f"Estimated model cost: ${state.get('usage', {}).get('cost_usd', 0):.4f}", ""]
    if best:
        text += [f"Best: {best['name']} at {best.get('speedup_vs_baseline', 1.0):.4f}x vs baseline", "",
                 "[Best source](best/source/) · [Rounds](rounds/)", ""]
    text += ["| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |", "|---|---|---|---|---|---|"]
    for entry in rounds:
        ms = f"{entry['ms']:.4g}" if isinstance(entry.get("ms"), (int, float)) else "-"
        speed = f"{entry['speedup_vs_baseline']:.4f}x" if isinstance(entry.get("speedup_vs_baseline"), (int, float)) else "-"
        built = "-" if entry.get("base_round") is None else entry["base_round"]
        text.append(f"| {entry['round']} | {entry['name']} | {built} | {entry.get('correct', False)} | {ms} | {speed} |")
    if not state.get("baseline_ready"):
        text += ["", "Baseline validation incomplete; no speedup is reported."]
    text += ["", "Every correct round is timed in alternating batches against the baseline (round 0).",
             "Profiler timing is never used for speedups.", "", "Usage:", "```json",
             json.dumps(state.get("usage", {}), indent=2), "```", ""]
    if state.get("baseline_ready"):
        store.publish_best(state)
    destination = run / "summary.md"
    destination.write_text("\n".join(text))
    return str(destination)


def run_campaign(path: Path) -> Path:
    """Run declared benchmarks and modes under the same configured caps."""
    import csv
    import uuid
    import yaml
    from .config import load_config
    from .loop import optimize
    from .schemas import load_benchmark

    path = Path(path).resolve()
    campaign = yaml.safe_load(path.read_text())
    config_path = (path.parent / campaign.get("config", "default.yaml")).resolve()
    output = (path.parent / campaign.get("output", "../runs/evaluation")).resolve() / uuid.uuid4().hex[:12]
    output.mkdir(parents=True)
    rows = []
    modes = campaign.get("modes", ["profiler_guided"])
    for benchmark in campaign["benchmarks"]:
        spec = load_benchmark(path.parent / benchmark)
        for mode in modes:
            for replicate in range(int(campaign.get("replicates", 1))):
                config = load_config(config_path, {"mode": mode})
                run = output / f"{spec['id']}-{mode}-{replicate}"
                optimize(spec, config, run)
                state = ArtifactStore(run).load_state()
                rounds = state.get("rounds") or []
                best = rounds[state["best"]] if rounds else {}
                rows.append({"benchmark": spec["id"], "mode": mode, "replicate": replicate,
                             "status": state["status"], "best": best.get("name"),
                             "speedup_vs_baseline": best.get("speedup_vs_baseline") if state.get("baseline_ready") else None,
                             "cost_usd": state["usage"].get("cost_usd", 0), "llm_calls": state["usage"].get("llm_calls", 0),
                             "baseline_valid": state.get("baseline_ready", False),
                             "reason": state.get("reason", ""), "run": str(run)})
                write_json(output / "results.json", rows)
    if rows:
        with (output / "results.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return output
