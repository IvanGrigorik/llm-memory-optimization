"""Single-agent method: one conversation that submits kernels with submit_kernel."""
import json

import pytest
from llm_fixtures import ScriptedModel

from memopt import loop
from test_loop import experiment, kernel, results  # noqa: F401  (fixture and helpers)


def submit(code, strategies=("Uncoalesced access",), summary="Coalesced the loads."):
    return ("submit_kernel", {"kernel": code, "summary": summary, "strategies": list(strategies)})


def run(experiment, monkeypatch, actions, **config_changes):
    spec, config, path, _ = experiment
    config["method"] = "single_agent"
    for group, values in config_changes.items():
        config[group] = {**config[group], **values} if isinstance(values, dict) else values
    model = ScriptedModel(actions)
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(spec, config, path)
    return json.loads((path / "internal/checkpoint.json").read_text()), model


def tool_replies(model, request):
    return [json.loads(m["content"]) if m["content"].startswith("{") else m["content"]
            for m in model.requests[request] if m["role"] == "tool"]


def test_each_correct_submission_is_a_round_with_its_profile_returned(experiment, monkeypatch):
    _, _, path, observed = experiment
    actions = [submit(kernel(0.5)), submit(kernel(0.25), ["Missing reuse", "Bank conflicts"])]
    # Exactly two model calls: the controller ends the run after the last round, without another request.
    state, model = run(experiment, monkeypatch, actions, mode="profiler_guided", limits={"max_rounds": 2})
    assert state["status"] == "complete", state.get("reason")
    assert len(model.requests) == 2 and observed["profiles"] == 3
    assert sorted(p.name for p in (path / "rounds").iterdir()) == [
        "round_00_baseline", "round_01_uncoalesced-access", "round_02_missing-reuse+bank-conflicts"]
    assert sorted(p.name for p in (path / "rounds/round_02_missing-reuse+bank-conflicts").iterdir()) == [
        "kernel", "profile", "results.json", "summary.md"]
    second = results(path, "round_02_missing-reuse+bank-conflicts")
    assert second["correct"] and second["attempts"] == 1 and second["base_round"] is None
    assert second["performance"]["speedup_vs_baseline"] == pytest.approx(8.0)
    assert state["best"] == 2
    # Only submit_kernel is offered; the task has the baseline code and profile.
    assert [t["function"]["name"] for t in model.options[0]["tools"]] == ["submit_kernel"]
    task = model.requests[0][1]["content"]
    assert "# Starting kernel: round 0" in task and "__global__ void vector_add" in task
    assert "# Profile of round 0" in task and "dram__bytes_read.sum" in task
    assert "Uncoalesced access" in model.requests[0][0]["content"]  # catalog in the system prompt
    reply = tool_replies(model, 1)[0]
    assert reply["result"] == "correct" and reply["round"] == 1 and reply["rounds_left"] == 1
    assert reply["speedup_vs_baseline"] == pytest.approx(4.0)
    assert reply["profile"]["metrics"][0]["name"] == "dram__bytes_read.sum"


def test_failures_repeat_the_round_until_the_limit_then_it_closes_as_failed(experiment, monkeypatch):
    _, _, path, _ = experiment
    actions = [submit(kernel(0.5), ["Not a strategy"]),        # invalid: tool error, no attempt used
               submit(kernel(0.5, "COMPILE_ERROR")),
               submit(kernel(0.5, "WRONG")),                    # second failure in a row closes round 1
               submit(kernel(0.5, "fixed"), ["Bank conflicts"])]
    state, model = run(experiment, monkeypatch, actions, limits={"max_rounds": 2, "max_repairs": 1})
    assert state["status"] == "complete", state.get("reason")
    assert "Unknown strategy names" in tool_replies(model, 1)[0]["error"]
    first = tool_replies(model, 2)[-1]
    assert first["result"] == "failed" and first["failed_check"] == "build" and first["attempts_left_in_round"] == 1
    assert "expected ';'" in first["error"]
    closed = tool_replies(model, 3)[-1]
    assert closed["failed_check"] == "cases" and "closed as failed" in closed["round_closed"]
    failed = results(path, "round_01_uncoalesced-access")
    assert failed["correct"] is False and failed["attempts"] == 2
    assert (path / "rounds/round_01_uncoalesced-access/kernel/kernel.cuh").read_text() == kernel(0.5, "WRONG")
    assert sorted(p.name for p in (path / "internal/rounds/round_01").glob("attempt-*")) == ["attempt-1", "attempt-2"]
    assert results(path, "round_02_bank-conflicts")["correct"]


def test_replies_without_a_submission_get_a_nudge_and_duplicates_are_rejected(experiment, monkeypatch):
    actions = ["I will now think about it.", submit(kernel(0.5)), submit(kernel(0.5)), submit(kernel(0.4))]
    state, model = run(experiment, monkeypatch, actions, limits={"max_rounds": 2})
    assert state["status"] == "complete", state.get("reason")
    nudge = model.requests[1][-1]
    assert nudge["role"] == "user" and "Nothing was submitted" in nudge["content"] and "Round 1 of 2" in nudge["content"]
    assert "already submitted" in tool_replies(model, 3)[-1]["error"]


def test_traces_are_saved_per_session_and_sliced_per_round(experiment, monkeypatch):
    _, _, path, _ = experiment
    state, _ = run(experiment, monkeypatch, [submit(kernel(0.5)), submit(kernel(0.25))], limits={"max_rounds": 2})
    assert state["status"] == "complete", state.get("reason")
    session = json.loads((path / "internal/single_agent/session_01.json").read_text())
    steps = [s for s in session["steps"] if s.get("step_number")]
    assert "model_input_messages" in steps[0] and "model_input_messages" not in steps[1]
    assert steps[1]["input_message_count"] == 4  # system, task, first call, its result
    first = json.loads((path / "internal/rounds/round_01/single_agent_trace.json").read_text())
    second = json.loads((path / "internal/rounds/round_02/single_agent_trace.json").read_text())
    assert first["state"] == second["state"] == "success"
    assert [s.get("step_number") for s in first["steps"]] == [None, 1]
    assert [s.get("step_number") for s in second["steps"]] == [None, 2]
    assert "continues the conversation of round 1" in second["steps"][0]["message"]


def test_step_limit_stops_the_run_and_keeps_the_unfinished_round(experiment, monkeypatch):
    _, _, path, _ = experiment
    actions = [submit(kernel(0.5, "COMPILE_ERROR")), "thinking", "still thinking"]
    state, _ = run(experiment, monkeypatch, actions, agent_steps={"single_agent": 3}, limits={"max_rounds": 2})
    assert state["status"] == "failed" and "step limit" in state["reason"]
    failed = results(path, "round_01_uncoalesced-access")
    assert failed["correct"] is False and failed["attempts"] == 1
    assert "stopped before the round ended" in failed["correctness"]["error"]


def test_without_the_catalog_the_agent_names_its_own_strategies(experiment, monkeypatch):
    _, _, path, _ = experiment
    actions = [submit(kernel(0.5), ["x" * 41]),                       # too long: tool error, no attempt used
               submit(kernel(0.5), ["Shared-memory tiling", "float4 loads"]),
               submit(kernel(0.25), ["Warp shuffle reduction"])]
    state, model = run(experiment, monkeypatch, actions, limits={"max_rounds": 2},
                       strategy_guidance={"show_catalog": False})
    assert state["status"] == "complete", state.get("reason")
    system = model.requests[0][0]["content"]
    assert "Uncoalesced access" not in system and "{{strategy_catalog}}" not in system
    assert "at most 40 characters" in tool_replies(model, 1)[0]["error"]
    assert "Catalog" not in json.dumps(model.options[0]["tools"])
    assert sorted(p.name for p in (path / "rounds").iterdir()) == [
        "round_00_baseline", "round_01_shared-memory-tiling+float4-loads", "round_02_warp-shuffle-reduction"]


def test_hiding_the_catalog_requires_the_single_agent():
    from memopt.strategies import catalog_source
    with pytest.raises(ValueError, match="only supported with method single_agent"):
        catalog_source({"strategy_guidance": {"source": "x.json", "show_catalog": False}})
