"""CLI/config checks use fake GPU entry points and actual local file contracts."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

import memopt
from memopt import cli
from memopt.config import load_config


@pytest.fixture(autouse=True)
def isolated_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "GPU_LOCK_PATH", tmp_path / "gpu.lock")


def write_yaml(tmp_path, value):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value))
    return path


def test_partial_config_merges_defaults_and_cli_overrides(tmp_path):
    path = write_yaml(tmp_path, {"model": {"model_id": "provider/model"}, "timing": {"batches": 3}})
    config = load_config(path, {"mode": "source_only", "cuda_arch": "sm_89"})
    assert config["timing"]["batches"] == 3
    assert config["timing"]["samples_per_batch"] > 0
    assert config["model"]["model_id"] == "provider/model"
    assert config["mode"] == "source_only"
    assert config["cuda_arch"] == "sm_89"


@pytest.mark.parametrize("value", [
    {"model": {"input_cost_per_million": -1}},
    {"model": {"output_cost_per_million": float("nan")}},
    {"model": {"timeout": float("inf")}},
    {"model": {"api_key": "not-allowed"}},
    {"model": {"api_base": "https://user:password@example.com/v1"}},
    {"model": {"api_base": "https://example.com/v1?api_key=secret"}},
    {"model": {"api_base": 123}},
    {"limits": {"max_llm_calls": 0}},
    {"limits": {"max_wall_minutes": 0}},
    {"limits": {"max_wall_minutes": -1}},
    {"limits": {"max_wall_minutes": True}},
    {"limits": {"max_wall_minutes": "unlimited"}},
    {"limits": {"max_wall_minutes": float("inf")}},
    {"timing": {"batches": 0}},
    {"limits": {"max_repairs": -1}},
    {"limits": {"max_kernel_revisions_per_round": 3}},
    {"method": "three_agent"},
    {"cuda_arch": "sm_80;execute"},
    {"sanitizer": "optional"},
])
def test_invalid_settings_are_rejected_before_execution(tmp_path, value):
    with pytest.raises(ValueError):
        load_config(write_yaml(tmp_path, value))


def test_null_disables_wall_limit_without_changing_other_limits(tmp_path):
    config = load_config(write_yaml(tmp_path, {"limits": {"max_wall_minutes": None}}))
    assert config["limits"]["max_wall_minutes"] is None
    assert config["limits"]["max_rounds"] == 5
    assert config["limits"]["max_cost_usd"] == 20
    assert config["model"]["timeout"] == 120


def test_doctor_is_diagnostic_by_default_and_strict_on_request(monkeypatch, capsys):
    monkeypatch.setattr("memopt.profiling.probe_environment", lambda: {"tools": {}, "gpus": [], "errors": []})
    assert cli.main(["doctor"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert not output["ready"]
    assert {"nvcc", "ncu", "CUDA GPU"} <= set(output["missing"])
    assert cli.main(["doctor", "--require-gpu"]) == 1


def test_source_only_doctor_does_not_require_ncu(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("memopt.profiling.probe_environment", lambda: {
        "tools": {"nvcc": {"available": True}, "compute-sanitizer": {"available": True}}, "gpus": [{"name": "test"}], "errors": [],
    })
    path = write_yaml(tmp_path, {"mode": "source_only"})
    assert cli.main(["doctor", "--config", str(path), "--require-gpu"]) == 0
    assert json.loads(capsys.readouterr().out)["ready"]


def test_native_execution_host_is_passed_to_baseline(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "load_benchmark", lambda path: {"id": "local-example", "source_dir": "source"})
    fake_loop = SimpleNamespace(baseline=lambda *args: calls.append(args) or args[-1])
    monkeypatch.setitem(sys.modules, "memopt.loop", fake_loop)
    monkeypatch.setattr(memopt, "loop", fake_loop, raising=False)
    output = tmp_path / "run"
    assert cli.main(["baseline", "--benchmark", "example.yaml", "--mode", "source_only", "--cuda-arch", "sm_89", "--output", str(output)]) == 0
    assert calls[0][0]["id"] == "local-example"
    assert calls[0][1]["cuda_arch"] == "sm_89"
    assert calls[0][2] == output.resolve()


def test_resume_uses_frozen_configuration(tmp_path, monkeypatch):
    calls = []
    fake_loop = SimpleNamespace(optimize=lambda *args, **kwargs: calls.append((args, kwargs)) or tmp_path)
    monkeypatch.setitem(sys.modules, "memopt.loop", fake_loop)
    monkeypatch.setattr(memopt, "loop", fake_loop, raising=False)
    assert cli.main(["optimize", "--resume", str(tmp_path)]) == 0
    assert calls == [((None, None, tmp_path.resolve()), {"resume": True})]
    assert cli.main(["optimize", "--resume", str(tmp_path), "--mode", "source_only"]) == 1
    assert len(calls) == 1
    assert cli.main(["optimize", "--resume", str(tmp_path), "--max-rounds", "20"]) == 0
    assert calls[1] == ((None, None, tmp_path.resolve()), {"resume": True, "max_rounds": 20})
    assert cli.main(["optimize", "--benchmark", "example.yaml", "--max-rounds", "20"]) == 1
    assert len(calls) == 2


def test_gpu_lock_rejects_concurrent_job_and_symlink(tmp_path):
    with cli.gpu_lock():
        with pytest.raises(RuntimeError, match="Another memopt GPU job"):
            with cli.gpu_lock():
                pass
    # Released lock is reusable; do not unlink active lock files.
    with cli.gpu_lock():
        pass
    cli.GPU_LOCK_PATH.unlink()
    target = tmp_path / "target"
    target.write_text("preserve")
    cli.GPU_LOCK_PATH.symlink_to(target)
    with pytest.raises(OSError):
        with cli.gpu_lock():
            pass
    assert target.read_text() == "preserve"


def test_report_does_not_acquire_gpu_lock(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("memopt.evaluation.report", lambda path: "summary.md")
    monkeypatch.setattr(cli, "gpu_lock", lambda: (_ for _ in ()).throw(AssertionError("unexpected GPU lock")))
    assert cli.main(["report", "--run", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "summary.md"


def test_doctor_requires_sanitizer_when_policy_requires_it(monkeypatch, capsys):
    monkeypatch.setattr("memopt.profiling.probe_environment", lambda: {
        "tools": {"nvcc": {"available": True}, "ncu": {"available": True}},
        "gpus": [{"name": "test"}], "errors": [],
    })
    assert cli.main(["doctor", "--require-gpu"]) == 1
    assert "compute-sanitizer" in json.loads(capsys.readouterr().out)["missing"]


@pytest.mark.parametrize("status", ["failed", "stopped"])
def test_failed_or_stopped_runs_have_failure_exit_status(tmp_path, monkeypatch, status):
    (tmp_path / "internal").mkdir()
    (tmp_path / "internal/checkpoint.json").write_text(json.dumps({"status": status}))
    fake_loop = SimpleNamespace(optimize=lambda *args, **kwargs: tmp_path)
    monkeypatch.setitem(sys.modules, "memopt.loop", fake_loop)
    monkeypatch.setattr(memopt, "loop", fake_loop, raising=False)
    assert cli.main(["optimize", "--resume", str(tmp_path)]) == 1
