from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from memopt.harness import Harness, process_environment, run_command


def driver(path: Path, outputs, correct: bool = True, samples=None) -> str:
    payload = {"correct": correct, "outputs": outputs}
    source = """import json, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if args.get('--mode') == 'time':
    samples = json.loads(%r)
    if samples is None:
        samples = [0.5] * int(args['--samples'])
    print(json.dumps({'samples_ms': samples}))
else:
    print(%r)
""" % (json.dumps(samples), json.dumps(payload))
    path.write_text(source)
    return str(path)


def harness(on_execute=None, **overrides):
    spec = {
        "run": [sys.executable, "{binary}", "--mode", "{mode}", "--size", "{size}", "--seed", "{seed}", "--warmups", "{warmups}", "--samples", "{samples}"],
        "correctness_cases": [{"id": "small", "size": 3, "seed": 1}],
        "atol": 1e-6, "rtol": 1e-5,
    }
    spec.update(overrides)
    return Harness(spec, {"timeouts": {"check": 2, "timing": 2}}, on_execute=on_execute)


def test_correct_candidate_matches_reference_and_counts_execution(tmp_path):
    calls = []
    h = harness(on_execute=lambda: calls.append(1))
    reference = driver(tmp_path / "ref.py", [1.0, 2.0, 3.0])
    candidate = driver(tmp_path / "candidate.py", [1.0, 2.000001, 3.0])
    result = h.check(candidate, reference)
    assert result["status"] == "passed"
    assert len(calls) == 2


def test_candidate_mismatch_is_rejected(tmp_path):
    reference = driver(tmp_path / "ref.py", [1.0, 2.0, 3.0])
    candidate = driver(tmp_path / "candidate.py", [1.0, 20.0, 3.0])
    result = harness().check(candidate, reference)
    assert result["status"] == "failed"
    assert "outputs[1]" in result["message"]
    assert "abs_error" in result["message"]


@pytest.mark.parametrize("bad", [[float("nan")], [float("inf")], [None], []])
def test_nonfinite_missing_or_wrong_shape_output_is_rejected(tmp_path, bad):
    reference = driver(tmp_path / "ref.py", [1.0])
    candidate = driver(tmp_path / "candidate.py", bad)
    assert harness().check(candidate, reference)["status"] == "failed"


def test_independent_cpu_check_cannot_be_overridden_by_matching_output(tmp_path):
    reference = driver(tmp_path / "ref.py", [1.0])
    candidate = driver(tmp_path / "candidate.py", [1.0], correct=False)
    assert harness().check(candidate, reference)["status"] == "failed"


def test_invalid_reference_stops_before_candidate_execution(tmp_path):
    calls = []
    reference = driver(tmp_path / "ref.py", [1.0], correct=False)
    candidate = driver(tmp_path / "candidate.py", [1.0])
    result = harness(on_execute=lambda: calls.append(1)).check(candidate, reference)
    assert result["status"] == "failed"
    assert "reference" in result["message"]
    assert len(calls) == 1


def test_integer_outputs_are_exact_even_with_large_float_tolerance(tmp_path):
    reference = driver(tmp_path / "ref.py", [100])
    candidate = driver(tmp_path / "candidate.py", [101])
    result = harness(atol=100).check(candidate, reference)
    assert result["status"] == "failed"
    assert "integer" in result["message"]


def test_timeout_has_a_bounded_process_lifetime(tmp_path):
    script = tmp_path / "sleep.py"
    script.write_text("import time\ntime.sleep(30)\n")
    result = run_command([sys.executable, str(script)], timeout=0.1)
    assert result["timed_out"]
    assert result["returncode"] != 0
    assert result["elapsed_seconds"] < 5


def test_credentials_are_not_forwarded_to_executables(tmp_path):
    script = tmp_path / "env.py"
    script.write_text("import json, os\nprint(json.dumps(dict(os.environ)))\n")
    result = run_command([sys.executable, str(script)], env={
        "PATH": "/bin:/usr/bin", "CUDA_VISIBLE_DEVICES": "1", "OPENAI_API_KEY": "test-only",
        "ANTHROPIC_API_KEY": "test-only", "AWS_SESSION_TOKEN": "test-only", "LC_SECRET": "test-only",
    })
    observed = json.loads(result["stdout"])
    assert observed["CUDA_VISIBLE_DEVICES"] == "1"
    assert not any(key in observed for key in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SESSION_TOKEN", "LC_SECRET"])
    assert process_environment({"PATH": "x", "SOME_TOKEN": "test-only"}) == {"PATH": "x"}


def test_timing_requires_requested_positive_finite_samples(tmp_path):
    good = driver(tmp_path / "good.py", [1.0])
    result = harness().time(good, {"size": 3}, warmups=1, samples=4)
    assert result["status"] == "passed"
    assert result["samples_ms"] == [0.5] * 4
    for index, values in enumerate([[1.0], [0.0] * 4, [-1.0] * 4, [float("nan")] * 4]):
        bad = driver(tmp_path / f"bad{index}.py", [1.0], samples=values)
        assert harness().time(bad, {"size": 3}, warmups=1, samples=4)["status"] == "failed"


def test_budget_exception_is_not_swallowed(tmp_path):
    def exhausted():
        raise RuntimeError("execution budget exhausted")
    binary = driver(tmp_path / "candidate.py", [1.0])
    with pytest.raises(RuntimeError, match="budget exhausted"):
        harness(on_execute=exhausted).check(binary, binary)


def test_successful_command_without_new_binary_cannot_reuse_stale_build(tmp_path):
    source = tmp_path / "source"
    build = tmp_path / "build"
    source.mkdir()
    build.mkdir()
    (build / "kernel").write_text("stale executable")
    h = harness(build=[sys.executable, "-c", "pass"])
    result = h.build(source, build)
    assert result["status"] == "failed"
    assert not (build / "kernel").exists()
