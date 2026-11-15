from __future__ import annotations

from unittest.mock import patch

import pytest

from memopt.harness import Harness, sanitize


def make_harness(callback=None):
    return Harness({
        "run": ["{binary}", "--mode", "{mode}", "--size", "{size}", "--seed", "{seed}"],
        "correctness_cases": [{"id": "tiny", "size": 1, "seed": 3}, {"id": "tail", "size": 257, "seed": 5}],
    }, {}, on_execute=callback)


def process_result(**overrides):
    result = {"returncode": 0, "stdout": '{"correct":true,"outputs":[1.0]}\n', "stderr": "", "timed_out": False, "truncated": False}
    result.update(overrides)
    return result


def test_missing_required_sanitizer_fails_without_launching(tmp_path):
    with patch("memopt.harness.shutil.which", return_value=None), patch("memopt.harness.run_command") as run:
        result = sanitize(make_harness(), str(tmp_path / "kernel"), {})
    assert result["status"] == "failed"
    assert "not found" in result["message"]
    run.assert_not_called()


def test_off_is_explicitly_skipped(tmp_path):
    with patch("memopt.harness.run_command") as run:
        result = sanitize(make_harness(), str(tmp_path / "kernel"), {"sanitizer": "off"})
    assert result["status"] == "skipped"
    run.assert_not_called()


def test_all_memory_shapes_and_representative_race_sync_are_checked(tmp_path):
    calls = []
    with patch("memopt.harness.shutil.which", return_value="/tool/compute-sanitizer"), patch("memopt.harness.run_command", return_value=process_result()) as run:
        result = sanitize(make_harness(lambda: calls.append(1)), str(tmp_path / "kernel"), {"timeouts": {"check": 17}})
    assert result["status"] == "passed"
    assert [check["tool"] for check in result["checks"]] == ["memcheck", "memcheck", "racecheck", "synccheck"]
    assert [check["case"]["size"] for check in result["checks"]] == [1, 257, 257, 257]
    assert len(calls) == run.call_count == 4
    for call in run.call_args_list:
        argv = call.args[0]
        assert argv[:2] == ["/tool/compute-sanitizer", "--tool"]
        assert argv[argv.index("--error-exitcode") + 1] == "99"
        assert call.kwargs["timeout"] == 17


@pytest.mark.parametrize("failure", [
    {"returncode": 99, "stderr": "invalid device read"},
    {"returncode": -9, "timed_out": True},
    {"stdout": '{"correct":false,"outputs":[1.0]}\n'},
    {"truncated": True},
])
def test_sanitizer_or_instrumented_driver_failure_rejects(tmp_path, failure):
    with patch("memopt.harness.shutil.which", return_value="/tool/compute-sanitizer"), patch("memopt.harness.run_command", return_value=process_result(**failure)) as run:
        result = sanitize(make_harness(), str(tmp_path / "kernel"), {})
    assert result["status"] == "failed"
    assert run.call_count == 1


def test_sanitizer_cannot_bypass_shared_execution_budget(tmp_path):
    def exhausted():
        raise RuntimeError("budget exhausted")
    with patch("memopt.harness.shutil.which", return_value="/tool/compute-sanitizer"), patch("memopt.harness.run_command") as run:
        with pytest.raises(RuntimeError, match="budget exhausted"):
            sanitize(make_harness(exhausted), str(tmp_path / "kernel"), {})
    run.assert_not_called()


def test_invalid_configuration_does_not_silently_skip_sanitization(tmp_path):
    result = sanitize(make_harness(), str(tmp_path / "kernel"), {"sanitizer": "optional"})
    assert result["status"] == "failed"
