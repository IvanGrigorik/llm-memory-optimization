"""Paired timing against the baseline, using timings with known behavior."""

import json
import math

import numpy as np
import pytest

from memopt.evaluation import measure, speedups


def timing_case(baseline, candidate):
    return {"baseline": np.asarray(baseline).tolist(), "candidate": np.asarray(candidate).tolist()}


def test_speedup_is_median_ratio_and_geometric_mean_across_cases():
    result = speedups({"small": timing_case([[4.0, 4.0], [4.2, 3.8]], [[2.0, 2.0], [2.1, 1.9]]),
                       "large": timing_case([[9.0]], [[1.0]])})
    assert result["case"] == "small"
    assert result["ms"] == pytest.approx(2.0) and result["baseline_ms"] == pytest.approx(4.0)
    assert result["cases"]["small"]["speedup_vs_baseline"] == pytest.approx(2.0)
    assert result["cases"]["large"]["speedup_vs_baseline"] == pytest.approx(9.0)
    assert result["speedup_vs_baseline"] == pytest.approx(math.sqrt(2.0 * 9.0))
    assert result["min_ms"] == pytest.approx(1.9) and result["max_ms"] == pytest.approx(2.1)
    assert result["baseline_min_ms"] == pytest.approx(3.8) and result["baseline_max_ms"] == pytest.approx(4.2)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_timing_samples_are_rejected(value):
    baseline = np.ones((3, 4))
    candidate = baseline.copy()
    candidate[1, 2] = value
    with pytest.raises(ValueError, match="nonpositive/nonfinite"):
        speedups({"invalid": timing_case(baseline, candidate)})


@pytest.mark.parametrize("baseline,candidate", [
    ([1, 2], [1, 2]),
    ([[1, 2], [1, 2]], [[1], [1]]),
    ([[[1]], [[1]]], [[[1]], [[1]]]),
    ([[], []], [[], []]),
])
def test_batches_require_matching_nonempty_two_dimensional_samples(baseline, candidate):
    with pytest.raises(ValueError):
        speedups({"bad_shape": timing_case(baseline, candidate)})


def test_no_performance_cases_is_an_error():
    with pytest.raises(ValueError, match="No performance cases"):
        speedups({})


class TimingHarness:
    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    def time(self, binary, case, warmups, samples):
        self.calls.append((binary, case["id"], warmups, samples))
        if len(self.calls) == self.fail_at:
            return {"status": "failed", "message": "real driver timeout"}
        base = 4.0 if case["id"] == "small" else 12.0
        value = base if binary == "baseline" else base / 1.25
        return {"status": "passed", "samples_ms": [value] * samples}


def test_measure_alternates_order_and_persists_raw_paired_samples(tmp_path):
    harness = TimingHarness()
    spec = {"performance_cases": [{"id": "small", "size": 33}, {"id": "large", "size": 65537}]}
    config = {"timing": {"warmups": 2, "batches": 3, "samples_per_batch": 7}}
    output = tmp_path / "timing" / "raw.json"
    result = measure(harness, "baseline", "candidate", spec, config, output)
    expected_order = ["baseline", "candidate", "candidate", "baseline", "baseline", "candidate"]
    assert [item[0] for item in harness.calls] == expected_order * 2
    assert [item[1] for item in harness.calls] == ["small"] * 6 + ["large"] * 6
    assert all(item[2:] == (2, 7) for item in harness.calls)
    saved = json.loads(output.read_text())
    assert np.asarray(saved["small"]["baseline"]).shape == (3, 7)
    assert result["speedup_vs_baseline"] == pytest.approx(1.25)
    assert result["ms"] == pytest.approx(3.2) and result["baseline_ms"] == pytest.approx(4.0)


def test_measure_aborts_when_a_driver_timing_fails(tmp_path):
    harness = TimingHarness(fail_at=2)
    config = {"timing": {"warmups": 1, "batches": 3, "samples_per_batch": 2}}
    with pytest.raises(RuntimeError, match="real driver timeout"):
        measure(harness, "baseline", "candidate", {"performance_cases": [{"id": "small", "size": 1}]}, config,
                tmp_path / "measurements.json")
    assert len(harness.calls) == 2


def test_default_timing_is_two_warmups_and_twenty_runs_per_kernel(tmp_path):
    from memopt.config import load_config
    config = load_config()
    assert config["timing"] == {"warmups": 2, "batches": 1, "samples_per_batch": 20}
    harness = TimingHarness()
    result = measure(harness, "baseline", "candidate", {"performance_cases": [{"id": "small", "size": 1}]},
                     config, tmp_path / "raw.json")
    assert harness.calls == [("baseline", "small", 2, 20), ("candidate", "small", 2, 20)]
    assert result["ms"] == result["min_ms"] == result["max_ms"] == pytest.approx(3.2)
    assert result["baseline_ms"] == pytest.approx(4.0) and result["speedup_vs_baseline"] == pytest.approx(1.25)
