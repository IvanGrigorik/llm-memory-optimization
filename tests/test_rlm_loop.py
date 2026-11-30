"""two_agent rounds with rlm.enabled: scripted models drive real sandboxed IPython kernels."""
import json
import sys

import pytest

pytest.importorskip("ipykernel")
pytest.importorskip("jupyter_client")
pytest.importorskip("jsonschema")

from llm_fixtures import ScriptedModel  # noqa: E402
from test_loop import experiment  # noqa: E402,F401  (a fixture)

from memopt import loop, rlm  # noqa: E402
from RLM_Agent_Core.landlock_exec import landlock_abi  # noqa: E402

pytestmark = pytest.mark.skipif(landlock_abi() < 1, reason="Landlock is unavailable on this kernel")


def cell(code):
    return ("ipython", {"code": code})


def answer(value):
    return cell(f"import json\njson.dump({value!r}, open('answer.json', 'w'))\nprint('written')")


def run(experiment, monkeypatch, actions, **config_changes):
    spec, config, path, _ = experiment
    config["rlm"] = {"enabled": True, "kernel_python": sys.executable, "context_window": 128000}
    for group, values in config_changes.items():
        config[group] = {**config[group], **values} if isinstance(values, dict) else values
    model = ScriptedModel(actions)
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(spec, config, path)
    return json.loads((path / "internal/checkpoint.json").read_text()), model


def tool_outputs(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


FINDER = [cell("code = await read_kernel(0)\nprint(code.splitlines()[0])"),
          answer({"base_round": 0, "strategies": ["Uncoalesced access"]}), "Done."]


def test_rlm_round_runs_finder_and_fixer_in_kernels(experiment, monkeypatch):
    _, _, path, _ = experiment
    fixer = [cell("base = await read_kernel(0)\nnew = base.replace('// original', '// ms=0.5')"),
             cell("import json\njson.dump({'kernel': new, 'summary': 'Coalesced the loads.'}, open('answer.json', 'w'))"),
             "Done."]
    state, model = run(experiment, monkeypatch, FINDER + fixer)
    assert state["status"] == "complete", state.get("reason")
    result = json.loads((path / "rounds/round_01_uncoalesced-access/results.json").read_text())
    assert result["correct"] and result["base_round"] == 0
    assert result["performance"]["speedup_vs_baseline"] == pytest.approx(4.0)
    assert (path / "rounds/round_01_uncoalesced-access/kernel/kernel.cuh").read_text() == (
        "// ms=0.5\n__global__ void vector_add(float* x) {}\n")
    # The model sees one tool; host tools are Python functions inside the kernel.
    assert all([tool["function"]["name"] for tool in options["tools"]] == ["ipython"] for options in model.options)
    assert "// original" in tool_outputs(model.requests[1])[0]
    finder_system = model.requests[0][0]["content"]
    assert "FIX: padded rows" in finder_system and "await read_summary(round)" in finder_system
    assert '"base_round"' in finder_system and '"Uncoalesced access"' in finder_system  # the answer schema
    assert "Fixture GPU" in model.requests[0][1]["content"]
    for role in ("finder", "fixer"):
        trace = json.loads((path / f"internal/rounds/round_01/{role}_trace.json").read_text())
        assert trace["engine"] == "rlm" and trace["state"] == "success"
        assert trace["steps"][1]["model_input_messages"][0]["role"] == "system"
    trace = json.loads((path / "internal/rounds/round_01/finder_trace.json").read_text())
    assert trace["output"] == {"base_round": 0, "strategies": ["Uncoalesced access"]}
    # Each turn names its model call, so the viewer links it to the logged response (no duplicates).
    logged = [json.loads(line) for line in (path / "internal/events.jsonl").read_text().splitlines()]
    calls = {(e["agent"], e["call_index"]) for e in logged if e["kind"] == "llm_response"}
    turns = [(role, step["call_index"]) for role in ("finder", "fixer")
             for step in json.loads((path / f"internal/rounds/round_01/{role}_trace.json").read_text())["steps"]
             if step.get("step_number") is not None]
    assert len(turns) == len(calls) == len(set(turns)) and set(turns) == calls


def test_fixer_repairs_in_the_same_kernel_and_rejected_answers_get_feedback(experiment, monkeypatch):
    _, _, path, _ = experiment
    fixer = [cell("base = await read_kernel(0)"),
             # Identical to the base kernel: the controller rejects it before building.
             cell("import json\njson.dump({'kernel': base, 'summary': 'none'}, open('answer.json', 'w'))"), "Done.",
             cell("json.dump({'kernel': base + '// COMPILE_ERROR\\n', 'summary': 'try'}, open('answer.json', 'w'))"),
             "Done.",
             # The repair reuses `base` from the earlier cells: the kernel kept its state.
             cell("json.dump({'kernel': base.replace('// original', '// ms=1.0'), 'summary': 'fixed'}, "
                  "open('answer.json', 'w'))"), "Done."]
    state, model = run(experiment, monkeypatch, FINDER + fixer)
    assert state["status"] == "complete", state.get("reason")
    result = json.loads((path / "rounds/round_01_uncoalesced-access/results.json").read_text())
    assert result["correct"] and result["attempts"] == 2
    users = [m["content"] for m in model.requests[-1] if m["role"] == "user"]
    assert any("identical to the code you were asked to change" in text for text in users)
    assert any("expected ';'" in text and "The controller built and checked your kernel" in text for text in users)


def test_reasoning_only_truncation_gives_the_tools_back(experiment, monkeypatch):
    """A turn whose reasoning fills the output limit gets a nudge with tools, not a text-only continuation."""
    from litellm import ModelResponse
    _, _, path, _ = experiment
    cut = ModelResponse(choices=[{"index": 0, "finish_reason": "length",
                                  "message": {"role": "assistant", "content": None, "reasoning_content": "long..."}}],
                        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    fixer = [cut, cut,
             cell("base = await read_kernel(0)\nimport json\njson.dump({'kernel': base.replace('// original', "
                  "'// ms=1.0'), 'summary': 'x'}, open('answer.json', 'w'))"), "Done."]
    state, model = run(experiment, monkeypatch, FINDER + fixer)
    assert state["status"] == "complete", state.get("reason")
    assert json.loads((path / "rounds/round_01_uncoalesced-access/results.json").read_text())["correct"]
    nudges = [m["content"] for m in model.requests[-2] if m["role"] == "user" and "whole output-token limit" in m["content"]]
    assert len(nudges) == 2
    assert all(options.get("tools") for options in model.options)  # the tools stay available after a cut-off turn
    cut_turns = [m for m in model.requests[-2] if m["role"] == "assistant" and "reached the output-token limit" in
                 (m.get("content") or "")]
    assert len(cut_turns) == 2 and not any(m.get("reasoning_content") for m in cut_turns)  # cut reasoning is dropped


def test_finder_profiles_on_demand_and_loads_the_json_in_its_kernel(experiment, monkeypatch):
    _, _, path, observed = experiment
    calls = []

    class FullProfiler:
        def __init__(self, *args):
            pass

        def collect_full(self, binary, source_hash, output_dir, case=None):
            calls.append(binary)
            output_dir.mkdir(parents=True, exist_ok=True)
            target = output_dir / "profile.json"
            target.write_text(json.dumps({"metrics": {"dram__bytes_read.sum": {"value": 4096.0, "unit": "byte"}},
                                          "sections": [], "rules": [{"rule": "UncoalescedGlobalAccess"}],
                                          "source": []}))
            return target

    monkeypatch.setattr(rlm, "Profiler", FullProfiler)
    finder = [cell("import json\np = await profile_kernel(0)\nq = await profile_kernel(0)\n"
                   "d = json.load(open(p))\nprint(p, d['metrics']['dram__bytes_read.sum']['value'], d['rules'][0]['rule'])"),
              answer({"base_round": 0, "strategies": ["Uncoalesced access"]}), "Done."]
    fixer = [cell("base = await read_kernel(0)\nimport json\njson.dump({'kernel': base.replace('// original', "
                  "'// ms=1.0'), 'summary': 'x'}, open('answer.json', 'w'))"), "Done."]
    state, model = run(experiment, monkeypatch, finder + fixer, mode="profiler_guided")
    assert state["status"] == "complete", state.get("reason")
    assert "profiles/round_00.json 4096.0 UncoalescedGlobalAccess" in tool_outputs(model.requests[1])[0]
    assert len(calls) == 1  # The second call reused the saved profile.
    assert (path / "rounds/round_00_baseline/profile/profile.json").is_file()
    assert (path / "internal/rounds/round_01/finder_workspace/profiles/round_00.json").is_file()
    # Only the baseline gets the automatic summary profile; RLM rounds are profiled on demand.
    assert observed["profiles"] == 1
    assert not (path / "rounds/round_01_uncoalesced-access/profile").exists()
    assert "profile_kernel" in model.requests[0][0]["content"]


def test_rlm_needs_a_kernel_interpreter_and_single_agent_needs_the_catalog(experiment, monkeypatch):
    spec, config, path, _ = experiment
    config["rlm"] = {"enabled": True, "kernel_python": str(path.parent / "missing/python"), "context_window": 128000}
    with pytest.raises(RuntimeError, match="setup_rlm_kernel.sh"):
        rlm.kernel_python(config)
    from memopt.config import load_config
    with pytest.raises(ValueError, match="needs strategy_guidance.show_catalog: true"):
        load_config(overrides={"rlm": {"enabled": True}, "method": "single_agent",
                               "strategy_guidance": {"show_catalog": False}})


def test_crashed_checks_get_a_sanitizer_diagnosis(monkeypatch, tmp_path):
    """A crashed candidate is rerun once under memcheck on its smallest crashed case; the findings join the message."""
    from memopt import harness as harness_module
    calls = []

    def fake_run(argv, cwd=None, timeout=120, env=None):
        calls.append(argv)
        return {"returncode": 1, "timed_out": False, "truncated": False, "stderr": "",
                "stdout": "========= COMPUTE-SANITIZER\n========= Invalid __global__ write of size 4 bytes\n"
                          "=========     at k()+0x10 in kernel.cuh:46\n========= ERROR SUMMARY: 1 error\n"}

    monkeypatch.setattr(harness_module, "run_command", fake_run)
    monkeypatch.setattr(harness_module.shutil, "which", lambda name: "/usr/bin/compute-sanitizer")
    h = harness_module.Harness({"run": ["{binary}", "--size", "{size}"], "correctness_cases": []}, {})
    crashed = [{"case": {"id": "big", "size": 100}, "candidate_process": {"returncode": 1}},
               {"case": {"id": "small", "size": 1}, "candidate_process": {"returncode": 1}}]
    hint = h._crash_diagnosis(str(tmp_path / "bin"), crashed)
    assert "case small" in hint and "kernel.cuh:46" in hint and "COMPUTE-SANITIZER" not in hint
    assert calls[0][-2:] == ["--size", "1"]
    assert h._crash_diagnosis(str(tmp_path / "bin"), [{"case": {"id": "x", "size": 1},
                                                        "candidate_process": {"returncode": 0}}]) is None


def test_only_the_newest_assistant_turn_resends_its_reasoning(experiment, monkeypatch):
    """Providers count resent reasoning as input; older turns' reasoning is dropped from the history."""
    from litellm import ModelResponse

    def thinking(code, note):
        return ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "reasoning_content": note,
            "tool_calls": [{"id": f"c-{note}", "type": "function",
                            "function": {"name": "ipython", "arguments": json.dumps({"code": code})}}]}}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    fixer = [thinking("base = await read_kernel(0)", "first thought"),
             thinking("x = 1", "second thought"),
             cell("import json\njson.dump({'kernel': base.replace('// original', '// ms=1.0'), 'summary': 'x'}, "
                  "open('answer.json', 'w'))"), "Done."]
    state, model = run(experiment, monkeypatch, FINDER + fixer)
    assert state["status"] == "complete", state.get("reason")
    third = model.requests[-2]  # the request after both thinking turns
    reasoning = [m.get("reasoning_content") for m in third if m["role"] == "assistant"]
    assert reasoning[-1] == "second thought" and "first thought" not in reasoning


def submit(code, strategies=("Uncoalesced access",)):
    return cell(f"r = await submit_kernel({code!r}, 'Coalesced the loads.', {list(strategies)!r})\n"
                "print(r['result'], round(r.get('speedup_vs_baseline') or 0, 3), r['rounds_left'], r.get('profile'))")


def run_single(experiment, monkeypatch, actions, **config_changes):
    experiment[1]["method"] = "single_agent"
    return run(experiment, monkeypatch, actions, **config_changes)


def test_single_agent_submits_from_ipython_and_profiles_on_demand(experiment, monkeypatch):
    from test_loop import kernel
    _, _, path, observed = experiment

    class FullProfiler:
        def __init__(self, *args):
            pass

        def collect_full(self, binary, source_hash, output_dir, case=None):
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "profile.json").write_text(json.dumps({"metrics": {}, "sections": [], "rules": [], "source": []}))

    monkeypatch.setattr(rlm, "Profiler", FullProfiler)
    actions = [submit(kernel(0.5)),
               cell("import json\np = await profile_kernel(1)\nprint(p, sorted(json.load(open(p))))"),
               answer({"summary": "too early"}), "Done.",          # rejected: one round is left
               submit(kernel(1.0, "WRONG")),                        # a failed attempt of round 2
               submit(kernel(0.25), ["Missing reuse"]),
               answer({"summary": "Round 2 is fastest."}), "Done."]
    state, model = run_single(experiment, monkeypatch, actions, mode="profiler_guided", limits={"max_rounds": 2})
    assert state["status"] == "complete", state.get("reason")
    assert state["best"] == 2 and [entry["correct"] for entry in state["rounds"]] == [True, True, True]
    second = json.loads((path / "rounds/round_02_missing-reuse/results.json").read_text())
    assert second["attempts"] == 2 and second["performance"]["speedup_vs_baseline"] == pytest.approx(8.0)
    outputs = tool_outputs(model.requests[-1])
    assert "correct 4.0 1 Not profiled yet. Call profile_kernel(1)" in outputs[0]
    assert "profiles/round_01.json ['metrics', 'rules', 'sections', 'source']" in outputs[1]
    assert outputs[3].startswith("failed 0 1 None") and outputs[4].startswith("correct 8.0 0")
    users = [m["content"] for m in model.requests[-1] if m["role"] == "user"]
    assert "# Starting kernel: round 0" in users[0] and "# Profile of round 0" not in users[0]
    assert any("1 rounds are left" in text for text in users)
    system = model.requests[0][0]["content"]
    assert "await submit_kernel(kernel, summary, strategies)" in system and "FIX: padded rows" in system
    assert observed["profiles"] == 1  # only the baseline's automatic summary profile
    # One trace per round, cut from the one conversation.
    first = json.loads((path / "internal/rounds/round_01/single_agent_trace.json").read_text())
    later = json.loads((path / "internal/rounds/round_02/single_agent_trace.json").read_text())
    assert first["engine"] == "rlm" and first["session"] == "session_01.json"
    assert sum(step.get("step_number") is not None for step in first["steps"]) == 1
    # Round 2 runs from the turn after round 1's submission to its own correct submission.
    assert sum(step.get("step_number") is not None for step in later["steps"]) == 5
    session = json.loads((path / "internal/single_agent/session_01.json").read_text())
    assert sum(step.get("step_number") is not None for step in session["steps"]) == len(actions)


def test_single_agent_run_fails_when_the_agent_stops_before_the_last_round(experiment, monkeypatch):
    from test_loop import kernel
    actions = [submit(kernel(0.5))] + [answer({"summary": "done"}), "Done."] * 4
    state, _ = run_single(experiment, monkeypatch, actions, limits={"max_rounds": 2})
    assert state["status"] == "failed" and "after 1 of 2 rounds" in state["reason"]
    assert [entry["correct"] for entry in state["rounds"]] == [True, True]


def test_resumed_single_agent_continues_the_same_conversation_and_variables(experiment, monkeypatch):
    from test_loop import kernel
    spec, config, path, _ = experiment
    first = [cell("notes = {'tile': 32}\nmine = 'kept'"), submit(kernel(0.5)),
             answer({"summary": "Round 1 done."}), "Done."]
    state, _ = run_single(experiment, monkeypatch, first, limits={"max_rounds": 1})
    assert state["status"] == "complete", state.get("reason")
    second = [cell("import json as j2\nprint(mine, notes['tile'], json.dumps([1]))"),  # variables and modules survive
              submit(kernel(0.25), ["Missing reuse"]),
              answer({"summary": "Round 2 is fastest."}), "Done."]
    model = ScriptedModel(second)
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    loop.optimize(None, None, path, resume=True, max_rounds=2)
    state = json.loads((path / "internal/checkpoint.json").read_text())
    assert state["status"] == "complete" and state["best"] == 2, state.get("reason")
    request = model.requests[0]
    users = [m["content"] for m in request if m["role"] == "user"]
    assert "# Starting kernel: round 0" in users[0]                      # the first session's task is still there
    assert users[-1].startswith("The run continues: 1 more rounds") and "variables and files are restored" in users[-1]
    assert sum(m["role"] == "assistant" for m in request) == len(first)  # every earlier turn is replayed
    assert "kept 32 [1]" in tool_outputs(model.requests[1])[-1]
    later = json.loads((path / "internal/rounds/round_02/single_agent_trace.json").read_text())
    assert later["session"] == "session_02.json"
    assert sum(step.get("step_number") is not None for step in later["steps"]) == 2  # only this round's turns


PERSISTENT = {"enabled": True, "persistent_finder": True, "kernel_python": sys.executable, "context_window": 128000}


def plan(base, text, extra=""):
    value = {"base_round": base, "strategies": ["Uncoalesced access"], "instructions": text}
    return cell(f"import json\n{extra}\njson.dump({value!r}, open('answer.json', 'w'))")


def write(code, summary="did it"):
    value = {"kernel": code, "summary": summary}
    return cell(f"import json\njson.dump({value!r}, open('answer.json', 'w'))")


def test_persistent_finder_plans_every_round_and_a_new_fixer_follows_its_instructions(experiment, monkeypatch):
    from test_loop import kernel
    _, _, path, _ = experiment

    class FullProfiler:
        def __init__(self, *args):
            pass

        def collect_full(self, binary, source_hash, output_dir, case=None):
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "profile.json").write_text(json.dumps({"metrics": {}, "sections": [], "rules": [], "source": []}))

    monkeypatch.setattr(rlm, "Profiler", FullProfiler)
    actions = [
        # Round 1. Finder keeps a note in a variable; Fixer may read only the assigned round and may profile.
        plan(0, "Make the loads contiguous.", "note = 'first plan'"), "Done.",
        cell("base = await read_kernel(0)\np = await profile_kernel(0)\nprint(p)"),
        write(kernel(0.5)), "Done.",
        # Round 2. The same Finder still has its variable; the new Fixer has none of round 1's Fixer.
        plan(1, "Pad the tile rows.", "print(note)"), "Done.",
        cell("try:\n    await read_kernel(0)\nexcept Exception as error:\n    print('refused', 'base' in globals())"),
        write(kernel(0.25)), "Done.",
    ]
    state, model = run(experiment, monkeypatch, actions, mode="profiler_guided", limits={"max_rounds": 2},
                       rlm=PERSISTENT)
    assert state["status"] == "complete", state.get("reason")
    assert state["best"] == 2 and [entry["base_round"] for entry in state["rounds"]] == [None, 0, 1]
    requests = model.requests
    # Finder's second round is the same conversation, told how round 1 went.
    second = requests[5]
    users = [m["content"] for m in second if m["role"] == "user"]
    assert "Plan this round" in users[0] and users[-1].startswith("# Result of round 1")
    assert "correct" in users[-1] and "did it" in users[-1] and "this is round 2 of 2" in users[-1]
    assert sum(m["role"] == "assistant" for m in second) == 2
    assert "first plan" in tool_outputs(requests[6])[-1]
    # Each Fixer starts fresh with Finder's instructions.
    first_fixer, second_fixer = requests[2], requests[7]
    assert "## Finder's instructions" in first_fixer[1]["content"] and "Make the loads contiguous." in first_fixer[1]["content"]
    assert "Pad the tile rows." in second_fixer[1]["content"] and len(second_fixer) == 2
    assert "profiles/round_00.json" in tool_outputs(requests[3])[0]
    assert "refused False" in tool_outputs(requests[8])[0]
    assert "Finder, the analyst who plans the run" in first_fixer[0]["content"]
    # One Finder conversation for the run; each round folder has its own part of it.
    whole = json.loads((path / "internal/finder/session_01.json").read_text())
    assert sum(step.get("step_number") is not None for step in whole["steps"]) == 4
    part = json.loads((path / "internal/rounds/round_02/finder_trace.json").read_text())
    assert sum(step.get("step_number") is not None for step in part["steps"]) == 2
    assert (path / "internal/rounds/round_02/finder_instructions.md").read_text() == "Pad the tile rows."


def test_persistent_finder_is_told_about_a_failed_round(experiment, monkeypatch):
    from test_loop import kernel
    actions = [plan(0, "First idea."), "Done.", write(kernel(1.0, "WRONG"), "tried"), "Done.",
               plan(0, "Second idea."), "Done.", write(kernel(0.5), "tried"), "Done."]
    state, model = run(experiment, monkeypatch, actions, limits={"max_rounds": 2, "max_repairs": 0}, rlm=PERSISTENT)
    assert state["status"] == "complete", state.get("reason")
    assert [entry["correct"] for entry in state["rounds"]] == [True, False, True]
    outcome = [m["content"] for m in model.requests[4] if m["role"] == "user"][-1]
    assert "failed after 1 submissions" in outcome and "## Failed submission 1" in outcome
    assert "outputs[3] differs" in outcome


def strategy(name, entry, round_number):
    return {"name": name, "profiling_signature": "sectors per request above 4", "fix": "contiguous lanes",
            "why_it_helps": "fewer sectors per load", "catalog_entry": entry, "introduced_in_round": round_number}


def test_after_the_last_round_the_persistent_finder_lists_the_fastest_kernels_strategies(experiment, monkeypatch):
    from test_loop import kernel
    _, _, path, _ = experiment
    report = {"strategies": [strategy("Contiguous loads", "Uncoalesced access", 1),
                             strategy("One block per SM", "new", 2)]}
    actions = [plan(0, "Make the loads contiguous.", "note = 'kept'"), "Done.", write(kernel(0.5)), "Done.",
               plan(1, "Balance the grid."), "Done.", write(kernel(0.25)), "Done.",
               # The report session: the same conversation and variables, one more question.
               answer({"strategies": [strategy("Too late", "new", 3)]}), "Done.",   # rejected: no such round
               cell(f"print(note)\nimport json\njson.dump({report!r}, open('answer.json', 'w'))"), "Done."]
    state, model = run(experiment, monkeypatch, actions, limits={"max_rounds": 2},
                       rlm={**PERSISTENT, "report_strategies": True})
    assert state["status"] == "complete", state.get("reason")
    saved = json.loads((path / "learned_strategies.json").read_text())
    assert saved["written_by"] == "finder" and saved["fastest_round"]["round"] == 2
    assert [(item["name"], item["in_catalog"]) for item in saved["strategies"]] == [
        ("Contiguous loads", True), ("One block per SM", False)]
    assert saved["strategies"][0]["introduced_round_result"]["speedup_vs_baseline"] == pytest.approx(4.0)
    text = (path / "learned_strategies.md").read_text()
    assert "## 2. One block per SM (new, not in the catalog)" in text and "catalog: Uncoalesced access" in text
    last = model.requests[-1]
    users = [m["content"] for m in last if m["role"] == "user"]
    assert "Plan this round" in users[0]                                   # the run's conversation is continued
    assert any("The fastest correct kernel is round 2" in text for text in users)
    assert any("is not a correct optimization round" in text for text in users)
    assert any("kept" in output for output in tool_outputs(last))           # and so are its variables


def test_strategies_can_be_written_for_a_finished_single_agent_run(experiment, monkeypatch):
    from test_loop import kernel
    _, _, path, _ = experiment
    state, _ = run_single(experiment, monkeypatch, [submit(kernel(0.5)), answer({"summary": "done"}), "Done."],
                          limits={"max_rounds": 1})
    assert state["status"] == "complete", state.get("reason")
    model = ScriptedModel([answer({"strategies": [strategy("Contiguous loads", "Uncoalesced access", 1)]}), "Done."])
    monkeypatch.setattr(loop, "create_model", lambda _: model)
    saved = json.loads(loop.strategies(path).read_text())
    assert saved["written_by"] == "single_agent" and len(saved["strategies"]) == 1
    assert "# Starting kernel: round 0" in model.requests[0][1]["content"]


def test_persistent_finder_may_name_a_strategy_that_is_not_in_the_catalog(experiment, monkeypatch):
    from test_loop import kernel
    _, _, path, _ = experiment
    value = {"base_round": 0, "strategies": ["Shared load volume", "Uncoalesced access"], "instructions": "Reuse it."}
    actions = [cell(f"import json\njson.dump({value!r}, open('answer.json', 'w'))"), "Done.", write(kernel(0.5)), "Done."]
    state, model = run(experiment, monkeypatch, actions, rlm=PERSISTENT)
    assert state["status"] == "complete", state.get("reason")
    assert state["rounds"][1]["strategies"] == ["Shared load volume", "Uncoalesced access"]
    assert (path / "rounds/round_01_shared-load-volume+uncoalesced-access").is_dir()
    assert "Shared load volume, Uncoalesced access" in model.requests[2][1]["content"]
    assert "not limited to the catalog" in model.requests[0][0]["content"]
