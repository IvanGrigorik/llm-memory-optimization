"""CPU contracts that protect experiment identity and shared accounting."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from memopt.artifacts import ArtifactStore, round_name, source_hash
from memopt.budget import Budget, BudgetExceeded
from memopt.schemas import BenchmarkSpec, as_object, load_benchmark, relative_path


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "original"
    directory.mkdir()
    (directory / "kernel.cuh").write_text("// original kernel\n")
    (directory / "driver.cu").write_text("// immutable driver\n")
    return directory


@pytest.fixture
def budget_config():
    return {
        "limits": {
            "max_llm_calls": 2,
            "max_gpu_invocations": 2,
            "max_wall_minutes": 10,
            "max_cost_usd": 1,
        },
        "model": {"input_cost_per_million": 2, "output_cost_per_million": 4},
    }


def manifest(source):
    return {
        "id": "example",
        "source_dir": str(source),
        "editable_paths": ["kernel.cuh"],
        "build": ["nvcc", "{source_dir}/driver.cu", "-o", "{binary}"],
        "run": ["{binary}", "--mode", "{mode}"],
        "correctness_cases": [{"id": "small", "size": 33}],
        "performance_cases": [{"id": "large", "size": 65536}],
        "kernel_name": "vector_add",
    }


@pytest.mark.parametrize("path", ["../kernel.cuh", "/tmp/kernel.cuh", "", ".", "a/../../outside", "a\\outside"])
def test_unsafe_relative_paths_are_rejected(path):
    with pytest.raises(ValueError):
        relative_path(path)


def test_benchmark_contract_rejects_duplicate_cases_and_unsafe_edit_paths(source):
    spec = manifest(source)
    BenchmarkSpec.model_validate(spec)
    spec["correctness_cases"] *= 2
    with pytest.raises(ValidationError, match="unique"):
        BenchmarkSpec.model_validate(spec)
    spec = manifest(source)
    spec["editable_paths"] = ["../outside.cuh"]
    with pytest.raises(ValidationError, match="relative path"):
        BenchmarkSpec.model_validate(spec)


def test_benchmark_loading_rejects_symlinked_source_files(source, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("not part of benchmark")
    (source / "alias.txt").symlink_to(outside)
    path = tmp_path / "benchmark.yaml"
    # JSON is a strict subset of YAML; avoid relying on YAML formatting details.
    path.write_text(json.dumps(manifest(source)))
    with pytest.raises(ValueError, match="symlinks"):
        load_benchmark(path)


def test_round_folders_are_named_after_their_strategies():
    assert round_name(0, []) == "round_00_baseline"
    assert round_name(3, ["Uncoalesced access", "Missing reuse"]) == "round_03_uncoalesced-access+missing-reuse"
    assert round_name(12, []) == "round_12_no-selection"
    assert as_object('{"status":"ok"}') == {"status": "ok"}
    with pytest.raises(ValueError, match="JSON object"):
        as_object(["not", "an", "object"])


def test_submissions_replace_only_the_editable_kernel(source, tmp_path):
    store = ArtifactStore(tmp_path / "run")
    original = tmp_path / "snapshot"
    import shutil
    shutil.copytree(source, original)
    before = source_hash(original)
    submitted = store.attempt_source(1, 1, original, "kernel.cuh", "// optimized kernel\n")
    assert (submitted / "kernel.cuh").read_text() == "// optimized kernel\n"
    assert (submitted / "driver.cu").read_text() == "// immutable driver\n"
    assert source_hash(original) == before
    assert submitted == store.root / "internal/rounds/round_01/attempt-1/source"


def test_checkpoint_round_trip_preserves_accepted_state_and_usage(tmp_path):
    store = ArtifactStore(tmp_path / "run")
    state = {"rounds": [{"round": 0, "name": "round_00_baseline"}], "best": 0, "usage": {"llm_calls": 3}, "round": 2}
    store.save_state(state)
    assert store.load_state() == state
    state["round"] = 3
    store.save_state(state)
    assert store.load_state()["round"] == 3
    assert not store.state_path.with_suffix(".json.tmp").exists()


def test_gpu_counter_enforces_cap_and_checkpoints_before_execution(budget_config):
    snapshots = []
    budget = Budget(budget_config, checkpoint=snapshots.append)
    budget.gpu()
    budget.gpu()
    with pytest.raises(BudgetExceeded, match="gpu_invocations"):
        budget.gpu()
    assert budget.snapshot()["gpu_invocations"] == 2
    assert [x["gpu_invocations"] for x in snapshots] == [1, 2]


def test_resume_preserves_consumed_wall_time_and_model_call_cap(budget_config, monkeypatch):
    now = [100.0]
    monkeypatch.setattr("memopt.budget.time.monotonic", lambda: now[0])
    budget = Budget(budget_config, usage={"elapsed_seconds": 12.0, "llm_calls": 2})
    now[0] += 7
    assert budget.snapshot()["elapsed_seconds"] == 19
    with pytest.raises(BudgetExceeded, match="llm_calls"):
        budget.consume("llm_calls", "max_llm_calls")
    now[0] += 600
    with pytest.raises(BudgetExceeded, match="Wall-time"):
        budget.check()


def test_model_guard_counts_requests_and_native_token_usage(budget_config):
    calls = []
    model = SimpleNamespace(generate=lambda *a, **k: (calls.append(1) or SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))))
    budget = Budget(budget_config)
    guarded = budget.guard_model(model)
    guarded.generate([])
    guarded.generate([])
    with pytest.raises(BudgetExceeded, match="llm_calls"):
        guarded.generate([])
    usage = budget.snapshot()
    assert len(calls) == usage["llm_calls"] == 2
    assert usage["input_tokens"] == 200
    assert usage["output_tokens"] == 100
    assert usage["cost_usd"] == pytest.approx(0.0008)


def test_failed_request_still_consumes_call_allowance(budget_config):
    def failure(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    budget = Budget(budget_config)
    guarded = budget.guard_model(SimpleNamespace(generate=failure))
    with pytest.raises(RuntimeError, match="provider unavailable"):
        guarded.generate([])
    assert budget.snapshot()["llm_calls"] == 1


@pytest.mark.parametrize("missing", ["input_cost_per_million", "output_cost_per_million"])
def test_model_guard_refuses_missing_pricing_before_a_request(budget_config, missing):
    budget_config["model"][missing] = None
    called = []
    model = SimpleNamespace(generate=lambda: called.append(1))
    with pytest.raises(ValueError, match="cost per million"):
        Budget(budget_config).guard_model(model)
    assert called == []


@pytest.mark.parametrize("usage", [None, SimpleNamespace(prompt_tokens=-1, completion_tokens=4)])
def test_missing_or_invalid_token_usage_stops_accounting(budget_config, usage):
    budget = Budget(budget_config)
    guarded = budget.guard_model(SimpleNamespace(generate=lambda: SimpleNamespace(usage=usage)))
    with pytest.raises(BudgetExceeded, match="token usage"):
        guarded.generate()
    assert budget.snapshot()["llm_calls"] == 1
