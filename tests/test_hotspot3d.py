"""The Hotspot3D adapter is restricted to the upstream run script's shape."""
from pathlib import Path

from memopt.config import load_config
from memopt.harness import Harness
from memopt.schemas import load_benchmark


ROOT = Path(__file__).resolve().parents[1]


def test_hotspot3d_uses_only_the_upstream_shape():
    spec = load_benchmark(ROOT / "benchmarks/manifests/rodinia_hotspot3d.yaml")
    assert spec["kernel_name"] == "hotspotOpt1"
    assert {case["size"] for case in spec["correctness_cases"] + spec["performance_cases"]} == {512}
    assert len(spec["performance_cases"]) == 1
    assert len({case["seed"] for case in spec["correctness_cases"]}) == 4


def test_hotspot3d_modes_and_heldout_seeds_preserve_the_same_shape():
    spec = load_benchmark(ROOT / "benchmarks/manifests/rodinia_hotspot3d.yaml")
    harness = Harness(spec, load_config(ROOT / "configs/hotspot3d_strategy.yaml"))
    heldout = [{**case, "seed": case["seed"] + 100003} for case in spec["correctness_cases"]]
    for case in spec["correctness_cases"] + spec["performance_cases"] + heldout:
        for mode in ("check", "time", "profile"):
            command = harness.command("/tmp/hotspot3d-test", mode, case)
            assert command[command.index("--size") + 1] == "512"
            assert command[command.index("--seed") + 1] == str(case["seed"])
