"""Benchmark manifest contract and small shared helpers."""
from __future__ import annotations

import json
from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


def relative_path(value: str) -> str:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in value:
        raise ValueError(f"Expected an allowed relative path: {value}")
    return path.as_posix()


class Case(BaseModel):
    id: str
    size: int = Field(gt=0)
    seed: int = 0


class BenchmarkSpec(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    source_dir: str
    editable_paths: list[str] = Field(min_length=1)
    build: list[str] = Field(min_length=1)
    run: list[str] = Field(min_length=1)
    correctness_cases: list[Case] = Field(min_length=1)
    performance_cases: list[Case] = Field(min_length=1)
    kernel_name: str
    atol: float = Field(default=1e-5, ge=0)
    rtol: float = Field(default=1e-5, ge=0)

    @model_validator(mode="after")
    def paths(self):
        self.editable_paths = [relative_path(p) for p in self.editable_paths]
        for cases in (self.correctness_cases, self.performance_cases):
            if len({c.id for c in cases}) != len(cases):
                raise ValueError("Case IDs must be unique")
        return self


def as_object(answer) -> dict:
    if isinstance(answer, str):
        answer = json.loads(answer)
    if not isinstance(answer, dict):
        raise ValueError("Final answer must be a JSON object")
    return answer


def load_benchmark(path: str | Path) -> dict:
    path = Path(path).resolve()
    data = BenchmarkSpec.model_validate(yaml.safe_load(path.read_text())).model_dump()
    source = (path.parent / data["source_dir"]).resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    for child in source.rglob("*"):
        if child.is_symlink():
            raise ValueError(f"Benchmark source cannot contain symlinks: {child}")
    for name in data["editable_paths"]:
        if not (source / name).is_file():
            raise ValueError(f"Editable source does not exist: {name}")
    data["source_dir"] = str(source)
    data["manifest_path"] = str(path)
    return data
