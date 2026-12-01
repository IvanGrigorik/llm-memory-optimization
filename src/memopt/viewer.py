"""Read-only saved-run access for the local Python dashboard."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

TEXT_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".md", ".txt", ".log", ".csv", ".diff",
                 ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".py", ".sh", ".slurm", ".lock"}
BINARY_SUFFIXES = {".ncu-rep", ".nsys-rep"}


def _json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _attempts(root, work):
    """Each Fixer submission and the controller's verdict on it."""
    attempts = []
    for path in sorted(work.glob("attempt-*"), key=lambda p: int(p.name.split("-")[-1])):
        if not path.is_dir():
            continue
        check = _json(path / "check.json", {}) or {}
        attempts.append({"number": int(path.name.split("-")[-1]), "path": path.relative_to(root).as_posix(),
                         "checked": bool(check), "correct": check.get("correct"),
                         "correctness": check.get("correctness", {})})
    return attempts


def _traces(root, work):
    """Saved agent conversations of one round: RLM/agent traces, or the Judge and Coder calls of method cudaforge."""
    files = {role: work / f"{role}_trace.json" for role in ("finder", "fixer", "single_agent")}
    files["cudaforge"] = work / "cudaforge_calls.json"
    return {role: path.relative_to(root).as_posix() for role, path in files.items() if path.is_file()}


def _rounds(root):
    """Round folders rounds/round_NN_<strategies>/, plus a round still in progress."""
    rounds = []
    rel = lambda path: path.relative_to(root).as_posix()
    published = set()
    for directory in sorted((root / "rounds").glob("round_[0-9][0-9]_*")):
        if not directory.is_dir() or directory.is_symlink():
            continue
        number = int(directory.name[6:8])
        published.add(number)
        work = root / "internal/rounds" / f"round_{number:02d}"
        traces = _traces(root, work)
        rounds.append({"number": number, "name": directory.name, "path": rel(directory),
                       "results": _json(directory / "results.json", {}), "traces": traces,
                       "attempts": _attempts(root, work), "in_progress": False})
    for work in sorted((root / "internal/rounds").glob("round_[0-9][0-9]")):
        number = int(work.name[6:8])
        if number in published or not work.is_dir() or work.is_symlink():
            continue
        traces = _traces(root, work)
        choice = (_json(work / "finder_trace.json", {}) or {}).get("output") or {}
        rounds.append({"number": number, "name": f"round_{number:02d}", "path": None,
                       "results": {"base_round": choice.get("base_round"), "strategies": choice.get("strategies") or []}
                                  if isinstance(choice, dict) else {},
                       "traces": traces, "attempts": _attempts(root, work), "in_progress": True})
    return sorted(rounds, key=lambda r: r["number"])


class RunLibrary:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def directory(self, name):
        if not name or name.startswith(".") or "/" in name or "\\" in name:
            raise ValueError("Invalid run name")
        path = self.root / name
        if path.is_symlink() or path.resolve().parent != self.root or not path.is_dir():
            raise FileNotFoundError("Run not found")
        return path

    def file(self, name, relative):
        root = self.directory(name)
        path = root / relative
        if (not relative or Path(relative).is_absolute() or "\\" in relative
                or any(part.startswith(".") for part in Path(relative).parts)
                or path.suffix.lower() not in TEXT_SUFFIXES | BINARY_SUFFIXES):
            raise ValueError("Unsupported artifact path")
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise FileNotFoundError("Artifact not found")
        return path

    def state(self, root):
        return _json(root / "internal/checkpoint.json") or _json(root / "state.json") or {}

    def summary(self, root):
        state = self.state(root)
        probe = _json(root / "probe.json", {})
        usage = state.get("usage") or probe.get("usage") or _json(root / "internal/model_usage.json", {})
        config = state.get("config", {})
        model = config.get("model", {})
        current = "rounds" in state and isinstance(state.get("rounds"), list)
        rounds = state.get("rounds") or []
        best = rounds[state.get("best", 0)] if current and rounds else {}
        if current:
            speedup = best.get("speedup_vs_baseline") if state.get("baseline_ready") else None
        else:  # Older layouts: shown as a plain file tree.
            final = state.get("final_comparison", {})
            speedup = final.get("speedup", 1.0 if state.get("baseline_ready") and state.get("current", {}).get("id") == "original" else None)
        return {"id": root.name, "benchmark": state.get("spec", {}).get("id", "reasoning check" if probe else "run"),
                "layout": "rounds" if current else ("probe" if probe else "legacy"),
                "status": state.get("status", "complete" if probe else "unknown"), "reason": state.get("reason", ""),
                "model": model.get("model_id", probe.get("model_id", "unknown")),
                "reasoning_effort": model.get("reasoning_effort", probe.get("reasoning_effort")),
                "mode": config.get("mode", "model_only"),
                "method": config.get("method", "two_agent") if current else None,
                "rlm": bool((config.get("rlm") or {}).get("enabled")) if current else False,
                "rounds": max(len(rounds) - 1, 0) if current else len([p for p in (root / "rounds").glob("*") if p.is_dir()]),
                "completed_rounds": state.get("round", state.get("iteration", 0)),
                "target_rounds": config.get("limits", {}).get("max_rounds"),
                "correct": sum(bool(r.get("correct")) for r in rounds[1:]),
                "speedup": speedup, "best": best.get("name"), "usage": usage,
                "modified": (root / "internal/checkpoint.json").stat().st_mtime if (root / "internal/checkpoint.json").exists() else root.stat().st_mtime}

    def reference(self, benchmark):
        """Times of an expert kernel for this benchmark, from an optional expert_reference.json beside the runs."""
        reference = (_json(self.root / "expert_reference.json") or {}).get(benchmark)
        return reference if isinstance(reference, dict) and isinstance(reference.get("cases"), dict) else None

    def index(self):
        runs = []
        if self.root.is_dir():
            for root in self.root.iterdir():
                if root.is_dir() and not root.is_symlink() and not root.name.startswith("."):
                    if any((root / p).exists() for p in ("internal/checkpoint.json", "state.json", "probe.json")):
                        runs.append(self.summary(root))
        return {"mode": "live", "generated_at": datetime.now(timezone.utc).isoformat(),
                "runs": sorted(runs, key=lambda r: r["modified"], reverse=True)}

    def inventory(self, name):
        root = self.directory(name)
        files = []
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if any(part.startswith(".") for part in relative.parts) or path.is_symlink() or not path.is_file():
                continue
            if "legacy" in relative.parts or path.suffix.lower() not in TEXT_SUFFIXES | BINARY_SUFFIXES:
                continue
            if not path.resolve().is_relative_to(root):
                continue
            files.append({"path": relative.as_posix(), "size": path.stat().st_size,
                          "binary": path.suffix.lower() in BINARY_SUFFIXES})
        return files

    def detail(self, name):
        root = self.directory(name)
        state = self.state(root)
        summary = self.summary(root)
        return {"summary": summary, "config": state.get("config", {}), "spec": state.get("spec", {}),
                "hardware": _json(root / "internal/environment.json") or _json(root / "environment.json"),
                "baseline_ready": state.get("baseline_ready", False), "best": state.get("best"),
                "reference": self.reference(state.get("spec", {}).get("id")),
                "rounds": _rounds(root) if summary["layout"] == "rounds" else [],
                "files": self.inventory(name), "probe": _json(root / "probe.json")}


def serve(runs: Path, host="127.0.0.1", port=8765):
    """Launch the unified local run timeline."""
    from .web_server import serve as serve_web
    serve_web(runs, host, port)
