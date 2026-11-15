"""Run folder layout: one folder per round with kernel, profile, summary and results.

    runs/<run>/
      run.yaml, summary.md
      rounds/round_00_baseline/            kernel/, profile/, summary.md, results.json
      rounds/round_01_<strategies>/        same four things
      best/                                fastest correct round (source + diff)
      internal/                            checkpoint, sources, builds, traces, attempts
"""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import yaml

from .strategies import METADATA_PATH, snapshot_guidance


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")
    temp.replace(path)


def source_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlink in immutable source")
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "unnamed"


def round_name(number: int, strategies: list[str] | None) -> str:
    if number == 0:
        return "round_00_baseline"
    label = "+".join(slug(name) for name in strategies) if strategies else "no-selection"
    return f"round_{number:02d}_{label}"


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def state_path(self):
        return self.root / "internal/checkpoint.json"

    @property
    def environment_path(self):
        return self.root / "internal/environment.json"

    def round_dir(self, name: str) -> Path:
        return self.root / "rounds" / name

    def work_dir(self, number: int) -> Path:
        """Controller-only files of a round: traces, attempts, builds, full sources."""
        return self.root / "internal/rounds" / f"round_{number:02d}"

    def discard_round(self, number: int) -> None:
        """Remove the partial output of an interrupted round before it reruns."""
        for path in (self.root / "rounds").glob(f"round_{number:02d}_*"):
            shutil.rmtree(path)
        if self.work_dir(number).exists():
            shutil.rmtree(self.work_dir(number))

    def metadata(self, spec, config):
        environment = json.loads(self.environment_path.read_text()) if self.environment_path.exists() else {}
        metadata = {"layout_version": 3, "benchmark": spec, "config": config, "hardware": environment}
        guidance = self.root / METADATA_PATH
        if guidance.exists():
            metadata["strategy_guidance"] = json.loads(guidance.read_text(encoding="utf-8"))
        (self.root / "run.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False))

    def initialize(self, spec: dict, config: dict) -> dict:
        """Snapshot catalog, prompts and the original source; return round 0's source info."""
        metadata = snapshot_guidance(self.root, config)
        directory = self.work_dir(0) / "source"
        shutil.copytree(spec["source_dir"], directory)
        self.metadata(spec, config)
        return {"source_dir": str(directory), "source_hash": source_hash(directory), "guidance": metadata}

    def attempt_source(self, number: int, attempt: int, original: Path, editable: str, code: str) -> Path:
        """Full source for one submission: the original files with the editable kernel replaced."""
        destination = self.work_dir(number) / f"attempt-{attempt}" / "source"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(original, destination)
        (destination / editable).write_text(code)
        return destination

    def publish_round(self, name: str, kernel_files: dict[str, str], summary: str, results: dict) -> Path:
        directory = self.round_dir(name)
        directory.mkdir(parents=True, exist_ok=True)
        for file, content in kernel_files.items():
            target = directory / "kernel" / file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        (directory / "summary.md").write_text(summary.rstrip() + "\n")
        write_json(directory / "results.json", results)
        return directory

    def publish_best(self, state):
        rounds = state.get("rounds") or []
        if not rounds:
            return
        best = rounds[state.get("best", 0)]
        source = Path(best["source_dir"])
        if source_hash(source) != best["source_hash"]:
            raise ValueError("Cannot publish a modified source snapshot")
        target = self.root / "best/source"
        staging = self.root / "internal/best-staging"
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(source, staging)
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(exist_ok=True)
        staging.rename(target)
        original = Path(rounds[0]["source_dir"])
        changes = []
        for name in state["spec"]["editable_paths"]:
            changes.extend(difflib.unified_diff((original / name).read_text().splitlines(True),
                                                (source / name).read_text().splitlines(True),
                                                fromfile="a/" + name, tofile="b/" + name))
        (self.root / "best/changes.diff").write_text("".join(changes))
        (self.root / "best/round.txt").write_text(best["name"] + "\n")

    def event(self, kind: str, **details) -> None:
        path = self.root / "internal/events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps({"time": time.time(), "kind": kind, **details}, default=str) + "\n")

    def save_state(self, state: dict) -> None:
        write_json(self.state_path, state)

    def load_state(self) -> dict:
        return json.loads(self.state_path.read_text())
