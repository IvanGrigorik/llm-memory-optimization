"""Round loop with scripted models and a CPU-only fake harness."""
import json
import re

import pytest
from llm_fixtures import ScriptedModel

from memopt import loop
from memopt.config import load_config

ORIGINAL = "// original\n__global__ void vector_add(float* x) {}\n"
CATALOG = {
    "Uncoalesced access": {"profiling signature": "SIGNATURE: excess sectors", "fix": "FIX: contiguous lanes"},
    "Bank conflicts": {"profiling signature": "SIGNATURE: shared conflicts", "fix": "FIX: padded rows"},
    "Missing reuse": {"profiling signature": "SIGNATURE: repeated loads", "fix": "FIX: reuse tiles"},
}


def kernel(ms=1.0, extra=""):
    """A fake kernel whose comment tells the fake harness how fast it is."""
    return f"// ms={ms} {extra}\n__global__ void vector_add(float* x) {{}}\n"


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "kernel.cuh").write_text(ORIGINAL)
    (source / "driver.cu").write_text("// immutable driver\n")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(CATALOG))
    spec = {"id": "vector-add", "source_dir": str(source), "editable_paths": ["kernel.cuh"],
            "correctness_cases": [{"id": "small", "size": 33, "seed": 1}],
            "performance_cases": [{"id": "large", "size": 1024, "seed": 2}],
            "kernel_name": "vector_add", "atol": 1e-5, "rtol": 1e-5,
            "contract": {"interface": "launch_vector_add(x, n, stream)", "build": "BUILD-DETAIL",
                         "timing": "TIMING-DETAIL"}}
    config = load_config(overrides={
        "mode": "source_only",
        "strategy_guidance": {"source": str(catalog)},
        "model": {"model_id": "scripted-test", "input_cost_per_million": 0, "output_cost_per_million": 0},
        "timing": {"warmups": 0, "batches": 2, "samples_per_batch": 3},
        "limits": {"max_rounds": 1, "max_repairs": 3},
    })
    observed = {"interrupt_once": False, "profiles": 0}

    class FakeHarness:
        def __init__(self, spec, config, on_execute=None):
            self.spec, self.on_execute = spec, on_execute

        def build(self, source_dir, output_dir):
            code = (source_dir / "kernel.cuh").read_text()
            if "COMPILE_ERROR" in code:
                return {"status": "failed", "binary": None, "message": "kernel.cuh(1): error: expected ';'"}
            output_dir.mkdir(parents=True, exist_ok=True)
            binary = output_dir / "kernel"
            binary.write_text(code)
            return {"status": "passed", "binary": str(binary), "message": "fixture build"}

        def check(self, binary, reference_binary, cases=None):
            if self.on_execute:
                self.on_execute()
            if "WRONG" in open(binary).read():
                return {"status": "failed", "message": "outputs[3] differs: 1.0 vs 2.0", "cases": []}
            return {"status": "passed", "message": "fixture comparison passed", "cases": cases or []}

        def time(self, binary, case, warmups, samples):
            code = open(binary).read()
            if observed["interrupt_once"] and "ms=" in code:
                observed["interrupt_once"] = False
                raise RuntimeError("timing worker interrupted")
            match = re.search(r"ms=([0-9.]+)", code)
            return {"status": "passed", "samples_ms": [float(match.group(1)) if match else 2.0] * samples}

    class FakeProfiler:
        def __init__(self, *args, **kwargs):
            pass

        def collect(self, binary, source_hash, output_dir, case=None, context=False):
            observed["profiles"] += 1
            output_dir.mkdir(parents=True, exist_ok=True)
            profile = {"case_id": "large", "kernel_name": "vector_add", "device": {"sm_count": 142},
                       "metrics": [{"name": "dram__bytes_read.sum", "value": 4096.0, "unit": "byte"}], "missing": [],
                       "derived": [{"name": "global_load_sectors_per_request", "value": 4.0}],
                       "launch": {"launch__registers_per_thread": 32}, "artifacts": []}
            (output_dir / "summary.json").write_text(json.dumps(profile))
            return profile

    monkeypatch.setattr(loop, "Harness", FakeHarness)
    monkeypatch.setattr(loop, "Profiler", FakeProfiler)
    monkeypatch.setattr(loop, "sanitize", lambda *args, **kwargs: {"status": "passed", "message": "CPU fixture"})
    monkeypatch.setattr(loop, "probe_environment", lambda: {"gpus": [{"name": "Fixture GPU", "compute_capability": "8.9"}]})
    return spec, config, tmp_path / "run", observed


def finder(base=0, strategies=("Uncoalesced access",), read=True):
    actions = [("read_kernel", {"round": base})] if read else []
    return actions + [("result", {"answer": {"base_round": base, "strategies": list(strategies)}})]


def fixer(code, summary="Coalesced the loads.", read_round=0):
    return [("read_kernel", {"round": read_round}), ("result", {"answer": {"kernel": code, "summary": summary}})]


def run(experiment, monkeypatch, actions, **config_changes):
    spec, config, path, _ = experiment
    for group, values in config_changes.items():
        config[group] = {**config[group], **values} if isinstance(values, dict) else values
    model = ScriptedModel(actions)
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(spec, config, path)
    return json.loads((path / "internal/checkpoint.json").read_text()), model


def results(path, name):
    return json.loads((path / "rounds" / name / "results.json").read_text())


def tool_names(options):
    return [tool["function"]["name"] for tool in options["tools"]]


def test_round_has_only_kernel_summary_and_results_and_is_timed_against_baseline(experiment, monkeypatch):
    _, _, path, _ = experiment
    state, model = run(experiment, monkeypatch, finder() + fixer(kernel(0.5)))
    assert state["status"] == "complete", state.get("reason")
    names = sorted(p.name for p in (path / "rounds").iterdir())
    assert names == ["round_00_baseline", "round_01_uncoalesced-access"]
    # Source-only runs have no profile folder; the other three are always there.
    assert sorted(p.name for p in (path / "rounds/round_01_uncoalesced-access").iterdir()) == ["kernel", "results.json", "summary.md"]
    assert (path / "rounds/round_01_uncoalesced-access/kernel/kernel.cuh").read_text() == kernel(0.5)
    assert (path / "rounds/round_01_uncoalesced-access/summary.md").read_text() == "Coalesced the loads.\n"
    result = results(path, "round_01_uncoalesced-access")
    assert result["correct"] and result["attempts"] == 1 and result["base_round"] == 0
    assert result["performance"]["speedup_vs_baseline"] == pytest.approx(4.0)  # 2.0 ms / 0.5 ms
    assert result["performance"]["baseline_ms"] == pytest.approx(2.0)
    assert state["best"] == 1
    assert (path / "best/source/kernel.cuh").read_text() == kernel(0.5)
    assert (path / "best/source/driver.cu").read_text() == "// immutable driver\n"
    assert "round_01_uncoalesced-access" in (path / "summary.md").read_text()
    # The catalog is in both system prompts; task messages are short Markdown.
    finder_messages, fixer_messages = model.requests[0], model.requests[2]
    for messages in (finder_messages, fixer_messages):
        assert "FIX: padded rows" in messages[0]["content"] and "SIGNATURE: excess sectors" in messages[0]["content"]
        task = messages[1]["content"]
        assert "Fixture GPU" in task and "launch_vector_add" in task
        assert "BUILD-DETAIL" not in task and "TIMING-DETAIL" not in task and "SIGNATURE" not in task
    assert "| 0 | round_00_baseline (fastest) |" in finder_messages[1]["content"]
    assert "Edit the kernel of round 0." in fixer_messages[1]["content"]
    assert "Uncoalesced access" in fixer_messages[1]["content"]
    assert tool_names(model.options[0]) == ["read_kernel", "read_summary"]  # source-only: no profile tools
    assert tool_names(model.options[2]) == ["read_kernel"]


def test_profiled_round_has_profile_and_finder_reads_it_by_round_number(experiment, monkeypatch):
    _, _, path, observed = experiment
    actions = [("read_profile", {"round": 0}), ("read_summary", {"round": 0})]
    actions += finder(read=False) + fixer(kernel(1.0))
    state, model = run(experiment, monkeypatch, actions, mode="profiler_guided")
    assert state["status"] == "complete", state.get("reason")
    assert observed["profiles"] == 2
    assert sorted(p.name for p in (path / "rounds/round_01_uncoalesced-access").iterdir()) == [
        "kernel", "profile", "results.json", "summary.md"]
    tool_results = [m["content"] for m in model.requests[2] if m["role"] == "tool"]
    profile = json.loads(tool_results[0])
    assert profile["metrics"][0]["name"] == "dram__bytes_read.sum"
    assert profile["derived"][0]["name"] == "global_load_sectors_per_request"
    assert profile["launch"] == {"launch__registers_per_thread": 32}
    assert "Original seed kernel." in tool_results[1] and '"correct": true' in tool_results[1]
    assert tool_names(model.options[0]) == ["read_kernel", "read_profile", "read_summary"]
    assert "sm_count: 142" in model.requests[0][1]["content"]


def test_failed_build_gets_a_repair_request_and_the_repair_is_kept(experiment, monkeypatch):
    _, _, path, _ = experiment
    actions = finder() + fixer(kernel(1.0, "COMPILE_ERROR"))
    actions.append(("result", {"answer": {"kernel": kernel(1.0), "summary": "Fixed the missing semicolon."}}))
    state, model = run(experiment, monkeypatch, actions)
    result = results(path, "round_01_uncoalesced-access")
    assert result["correct"] and result["attempts"] == 2
    repair = model.requests[-1][-1]["content"]
    assert "expected ';'" in repair and "Attempt 1 failed" in repair and "Repairs left after this one: 2" in repair
    assert (path / "internal/rounds/round_01/attempt-1/check.json").exists()
    assert (path / "rounds/round_01_uncoalesced-access/kernel/kernel.cuh").read_text() == kernel(1.0)
    assert (path / "rounds/round_01_uncoalesced-access/summary.md").read_text() == "Fixed the missing semicolon.\n"


def test_round_fails_after_repairs_run_out_and_cannot_be_a_base(experiment, monkeypatch):
    _, _, path, _ = experiment
    wrong = {"kernel": kernel(1.0, "WRONG"), "summary": "Tried it."}
    actions = finder() + fixer(wrong["kernel"])
    actions.append(("result", {"answer": {**wrong, "kernel": kernel(1.0, "WRONG again")}}))
    # Round 2: Finder first picks the failed round, gets feedback, then picks round 0.
    actions += [("result", {"answer": {"base_round": 1, "strategies": ["Bank conflicts"]}})]
    actions += finder(0, ["Bank conflicts"]) + fixer(kernel(1.0))
    state, model = run(experiment, monkeypatch, actions, limits={"max_rounds": 2, "max_repairs": 1})
    assert state["status"] == "complete", state.get("reason")
    failed = results(path, "round_01_uncoalesced-access")
    assert failed["correct"] is False and failed["attempts"] == 2 and failed["performance"] is None
    assert failed["correctness"]["cases"] == "failed" and "outputs[3] differs" in failed["correctness"]["error"]
    assert (path / "rounds/round_01_uncoalesced-access/kernel/kernel.cuh").read_text() == kernel(1.0, "WRONG again")
    feedback = [m["content"] for request in model.requests for m in request if m["role"] == "user"]
    assert any("base_round must be the number of a correct round: [0]" in text for text in feedback)
    assert results(path, "round_02_bank-conflicts")["base_round"] == 0
    assert state["best"] == 2


def test_finder_can_build_on_an_older_round_and_best_stays_on_the_fastest(experiment, monkeypatch):
    _, _, path, _ = experiment
    actions = finder() + fixer(kernel(0.5))                      # round 1: 4x
    actions += finder(1, ["Missing reuse"]) + fixer(kernel(1.0), read_round=1)   # round 2: 2x, slower
    actions += finder(1, ["Bank conflicts"]) + fixer(kernel(0.8), read_round=1)  # round 3 built on round 1
    state, model = run(experiment, monkeypatch, actions, limits={"max_rounds": 3, "max_repairs": 3})
    assert state["status"] == "complete", state.get("reason")
    assert [r["base_round"] for r in state["rounds"]] == [None, 0, 1, 1]
    assert state["best"] == 1
    assert (path / "best/source/kernel.cuh").read_text() == kernel(0.5)
    round3_fixer = model.requests[-2][1]["content"]
    assert "Edit the kernel of round 1." in round3_fixer
    assert "Missing reuse" in round3_fixer and "2.000x vs baseline" in round3_fixer


def test_invalid_answers_get_feedback_without_using_repairs(experiment, monkeypatch):
    _, _, path, _ = experiment
    actions = [("result", {"answer": {"base_round": 0, "strategies": ["Uncoalesced memory access"]}})]
    actions += finder(read=False)
    actions += [("result", {"answer": {"kernel": ORIGINAL, "summary": "No change."}})]  # identical to the base
    actions += fixer(kernel(1.0))
    state, model = run(experiment, monkeypatch, actions)
    feedback = [m["content"] for request in model.requests for m in request if m["role"] == "user"]
    assert any("Unknown strategy names" in text and "Allowed names" in text for text in feedback)
    assert any("identical to the code you were asked to change" in text for text in feedback)
    assert results(path, "round_01_uncoalesced-access")["attempts"] == 1


def test_resume_reruns_an_interrupted_round(experiment, monkeypatch):
    spec, config, path, observed = experiment
    observed["interrupt_once"] = True
    model = ScriptedModel(finder() + fixer(kernel(0.5)))
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(spec, config, path)
    state = json.loads((path / "internal/checkpoint.json").read_text())
    assert state["status"] == "failed" and state["round"] == 0
    assert (path / "internal/rounds/round_01").exists()
    model = ScriptedModel(finder(0, ["Missing reuse"]) + fixer(kernel(0.25)))
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(None, None, path, resume=True)
    state = json.loads((path / "internal/checkpoint.json").read_text())
    assert state["status"] == "complete", state.get("reason")
    assert sorted(p.name for p in (path / "rounds").iterdir()) == ["round_00_baseline", "round_01_missing-reuse"]
    assert results(path, "round_01_missing-reuse")["performance"]["speedup_vs_baseline"] == pytest.approx(8.0)


def test_resume_with_more_rounds_continues_a_completed_run(experiment, monkeypatch):
    spec, config, path, _ = experiment
    model = ScriptedModel(finder() + fixer(kernel(0.5)))
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(spec, config, path)
    assert json.loads((path / "internal/checkpoint.json").read_text())["status"] == "complete"
    with pytest.raises(ValueError, match="below"):
        loop.optimize(None, None, path, resume=True, max_rounds=0)
    model = ScriptedModel(finder(1, ["Missing reuse"]) + fixer(kernel(0.25)))
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(None, None, path, resume=True, max_rounds=2)
    state = json.loads((path / "internal/checkpoint.json").read_text())
    assert state["status"] == "complete" and state["round"] == 2 and state["config"]["limits"]["max_rounds"] == 2
    assert "max_rounds: 2" in (path / "run.yaml").read_text()
    assert results(path, "round_02_missing-reuse")["base_round"] == 1


def test_finder_step_limit_records_a_failed_round(experiment, monkeypatch):
    _, _, path, _ = experiment
    actions = [("read_kernel", {"round": 0})] * 2
    state, _ = run(experiment, monkeypatch, actions, agent_steps={"finder": 2})
    assert state["status"] == "complete"
    result = results(path, "round_01_no-selection")
    assert result["correct"] is False and "Finder did not return" in result["correctness"]["error"]


def test_cudaforge_method_judges_then_codes_on_the_previous_round(experiment, monkeypatch):
    from memopt import cudaforge
    _, _, path, _ = experiment
    monkeypatch.setattr(cudaforge, "collect_metrics", lambda *args: {"dram__bytes_read.sum": "42"})
    judge = '```json\n{"bottleneck": "b", "optimisation method": "Coalesce the loads", "modification plan": "p"}\n```'
    state, model = run(experiment, monkeypatch, [
        judge, "Here it is:\n```cpp\n" + kernel(0.5) + "```",        # round 1: optimise round 0
        judge, "no code in this reply",                              # round 2: Coder fails
        '{"critical_issue": "missing code"}', "```cpp\n" + kernel(0.25) + "```",  # round 3: repair
    ], mode="profiler_guided", method="cudaforge", limits={"max_rounds": 3})
    rounds = state["rounds"]
    assert [r["correct"] for r in rounds] == [True, True, False, True]
    assert rounds[1]["strategies"] == ["Coalesce the loads"] and rounds[1]["base_round"] == 0
    assert rounds[3]["strategies"] == ["CudaForge repair"] and rounds[3]["base_round"] == 2
    assert state["best"] == 3 and state["status"] == "complete"
    # The Judge sees the metrics and the current kernel; the repair works on the fastest correct kernel
    # because the failed round left no code.
    assert '"dram__bytes_read.sum": "42"' in model.requests[0][-1]["content"]
    assert "ms=0.5" in model.requests[2][-1]["content"] and "ms=0.5" in model.requests[5][-1]["content"]
    assert "Coder returned no code block" in model.requests[4][-1]["content"]
    assert all("tools" not in options or not options["tools"] for options in model.options)
    calls = json.loads((path / "internal/rounds/round_01/cudaforge_calls.json").read_text())
    assert [call["agent"] for call in calls] == ["judge", "coder"]
