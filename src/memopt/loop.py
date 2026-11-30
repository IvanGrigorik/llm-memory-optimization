"""Optimization rounds.

Round 0 is the original kernel. With method two_agent, each later round:

1. Finder reads earlier rounds through tools and returns {"base_round", "strategies"}.
2. Fixer reads kernels through tools and returns {"kernel", "summary"}.
3. The controller builds and checks the kernel. On failure it sends Fixer the
   error and asks for a repair, up to limits.max_repairs times.
4. A correct kernel is timed against round 0 and profiled.

With method single_agent, one conversation submits kernels with submit_kernel.
Each submission gets the same checks; a round ends with a correct submission
(timed and profiled, the profile returned to the agent) or after 1 + max_repairs
failures in a row. The run ends after max_rounds rounds.

Each round folder holds exactly: kernel/, profile/, summary.md, results.json.
"""
from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
import re

from .agents import RUNNER_VERSION, _prompt, build_agent, create_model, run_agent
from . import context as messages
from .artifacts import ArtifactStore, round_name, source_hash, write_json
from .budget import Budget, BudgetExceeded
from .evaluation import measure, report
from .harness import Harness, sanitize
from .profiling import KernelNotProfiled, Profiler, probe_environment
from .strategies import free_labels, load_guidance, show_catalog
from .tool_api import FreeSubmission, Submission, Tool
from .tools import RoundTools, agent_profile

MAX_KERNEL_CHARS = 200_000
ERROR_CHARS = 4000
HELDOUT_SEED_OFFSET = 100003


def rlm_enabled(config: dict) -> bool:
    """The agents run as RLM agents (memopt.rlm); needs the optional RLM_Agent_Core dependencies."""
    return bool((config.get("rlm") or {}).get("enabled"))


def _attach(store, state):
    def checkpoint(usage):
        state["usage"] = usage
        store.save_state(state)
    budget = Budget(state["config"], state.get("usage"), checkpoint, event=store.event)
    return budget, Harness(state["spec"], state["config"], on_execute=budget.gpu)


def _require_runner(state):
    if state.get("runner") != RUNNER_VERSION:
        raise ValueError("This run uses an older protocol and cannot be resumed. Start a new run; "
                         "its files remain viewable.")


def _declares(code: str, kernel: str) -> bool:
    return re.search(r"__global__[^;{]*?\b" + re.escape(kernel) + r"\s*\(", code, re.S) is not None


def _correctness(stage_results=None, error=None):
    result = {"build": None, "cases": None, "heldout": None, "sanitizer": None, "error": error}
    result.update(stage_results or {})
    return result


def _check(store, harness, state, number: int, attempt: int, code: str) -> dict:
    """Build and check one submitted kernel. Stops at the first failing stage."""
    spec, config = state["spec"], state["config"]
    original = state["rounds"][0]
    editable = spec["editable_paths"][0]
    source = store.attempt_source(number, attempt, Path(original["source_dir"]), editable, code)
    work = source.parent
    stages = {}

    def fail(stage, message):
        stages[stage] = "failed"
        result = {"correct": False, "correctness": _correctness(stages, str(message)[-ERROR_CHARS:]),
                  "source_dir": str(source)}
        write_json(work / "check.json", result)
        return result

    kernel = spec["kernel_name"]
    original_code = (Path(original["source_dir"]) / editable).read_text()
    if _declares(original_code, kernel) and not _declares(code, kernel):
        return fail("build", f"No __global__ kernel named '{kernel}' was found. Keep the literal kernel name "
                             f"'{kernel}' for the main kernel; profiling selects it by that name.")
    built = harness.build(source, work / "build")
    write_json(work / "build.json", built)
    if built["status"] != "passed":
        return fail("build", "Compilation failed:\n" + str(built.get("message", "")))
    stages["build"] = "passed"
    checked = harness.check(built["binary"], original["binary"])
    write_json(work / "correctness.json", checked)
    if checked["status"] != "passed":
        return fail("cases", "Correctness check failed: " + str(checked.get("message", "")))
    stages["cases"] = "passed"
    # New random inputs for the same shapes, compared with the original kernel.
    heldout = [{**case, "id": case["id"] + "-heldout", "seed": case.get("seed", 0) + HELDOUT_SEED_OFFSET}
               for case in spec["correctness_cases"]]
    checked = harness.check(built["binary"], original["binary"], heldout)
    write_json(work / "heldout.json", checked)
    if checked["status"] != "passed":
        return fail("heldout", "Held-out correctness check (new random inputs) failed: " + str(checked.get("message", "")))
    stages["heldout"] = "passed"
    clean = sanitize(harness, built["binary"], config)
    write_json(work / "sanitizer.json", clean)
    if clean["status"] == "failed":
        return fail("sanitizer", "compute-sanitizer failed: " + str(clean.get("message", "")))
    stages["sanitizer"] = clean["status"]
    digest = source_hash(source)
    if (source / editable).read_text() != code:
        raise RuntimeError("Submitted source changed during checking")
    result = {"correct": True, "correctness": _correctness(stages), "source_dir": str(source),
              "source_hash": digest, "binary": built["binary"]}
    write_json(work / "check.json", result)
    return result


def _publish(store, state, entry: dict, code: str | None, correctness: dict, performance: dict | None, extra=None):
    spec = state["spec"]
    files = {spec["editable_paths"][0]: code} if code is not None else {}
    results = {"correct": entry["correct"], "correctness": correctness, "performance": performance,
               "attempts": entry["attempts"], "base_round": entry["base_round"], "strategies": entry["strategies"],
               **(extra or {})}
    store.publish_round(entry["name"], files, entry["summary"] or "(no summary)", results)
    state["rounds"].append(entry)
    if entry["correct"] and entry["speedup_vs_baseline"] > state["rounds"][state["best"]]["speedup_vs_baseline"]:
        state["best"] = entry["round"]
    state["round"] = entry["round"]
    store.event("round", **{k: v for k, v in entry.items() if k not in {"summary", "source_dir", "binary"}})
    store.save_state(state)


def _reject(store, state, number, strategies, base, summary, error, code=None, attempts=0, correctness=None):
    entry = {"round": number, "name": round_name(number, strategies), "strategies": strategies,
             "base_round": base, "correct": False, "attempts": attempts, "summary": summary,
             "error": error, "ms": None, "speedup_vs_baseline": None}
    _publish(store, state, entry, code, correctness or _correctness(error=error), None)
    return entry


def _accept(store, state, harness, number, strategies, base, attempts, code, summary, result):
    """Time a correct kernel against round 0, profile it and publish its round."""
    spec, config = state["spec"], state["config"]
    name = round_name(number, strategies)
    performance = measure(harness, state["rounds"][0]["binary"], result["binary"], spec, config,
                          store.work_dir(number) / "timings.json")
    extra = {}
    # RLM Finder profiles rounds on demand with profile_kernel instead.
    if config["mode"] == "profiler_guided" and not rlm_enabled(config):
        try:
            Profiler(harness, spec, config).collect(result["binary"], result["source_hash"], store.round_dir(name) / "profile")
        except KernelNotProfiled as exc:
            extra["profile_error"] = str(exc)
    entry = {"round": number, "name": name, "strategies": strategies, "base_round": base, "correct": True,
             "attempts": attempts, "summary": summary, "error": None, "ms": performance["ms"],
             "speedup_vs_baseline": performance["speedup_vs_baseline"], "source_dir": result["source_dir"],
             "source_hash": result["source_hash"], "binary": result["binary"]}
    cases = performance.get("cases") or {}
    if len(cases) > 1:  # Several timed shapes: the agents are shown each one, not only the combined speedup.
        entry["cases"] = {name: {"ms": case["ms"], "speedup_vs_baseline": case["speedup_vs_baseline"]}
                          for name, case in cases.items()}
    _publish(store, state, entry, code, result["correctness"], performance, extra)
    return entry


def baseline(spec: dict | None, config: dict | None, output: Path, resume=False) -> Path:
    store = ArtifactStore(output)
    if store.state_path.exists() and not resume:
        raise ValueError("Output already contains a run; use --resume or choose a new directory")
    if resume:
        state = store.load_state()
        _require_runner(state)
        spec, config = state["spec"], state["config"]
    else:
        initialized = store.initialize(spec, config)
        state = {"runner": RUNNER_VERSION, "status": "running", "spec": spec, "config": config,
                 "strategy_guidance": initialized["guidance"],
                 "original": {"source_dir": initialized["source_dir"], "source_hash": initialized["source_hash"]},
                 "rounds": [], "best": 0, "round": 0, "usage": {}}
    budget, harness = _attach(store, state)
    try:
        load_guidance(store.root, state["strategy_guidance"])
        original = state["original"]
        source = Path(original["source_dir"])
        if source_hash(source) != original["source_hash"]:
            raise ValueError("Original source changed; cannot run the baseline")
        write_json(store.environment_path, probe_environment())
        store.metadata(spec, config)
        work = store.work_dir(0)
        built = harness.build(source, work / "build")
        write_json(work / "build.json", built)
        if built["status"] != "passed":
            raise RuntimeError("Original compilation failed: " + built.get("message", ""))
        checked = harness.check(built["binary"], built["binary"])
        write_json(work / "correctness.json", checked)
        if checked["status"] != "passed":
            raise RuntimeError("Original/reference correctness failed: " + checked["message"])
        sanitized = sanitize(harness, built["binary"], config)
        write_json(work / "sanitizer.json", sanitized)
        if sanitized["status"] == "failed":
            raise RuntimeError(sanitized["message"])
        timings = {}
        for case in spec["performance_cases"]:
            sample = harness.time(built["binary"], case, config["timing"]["warmups"], config["timing"]["samples_per_batch"])
            if sample["status"] != "passed":
                raise RuntimeError("Original timing failed: " + sample["message"])
            timings[case["id"]] = sample
        write_json(work / "timings.json", timings)
        name = round_name(0, [])
        first = spec["performance_cases"][0]["id"]
        samples = sorted(timings[first]["samples_ms"])
        ms = samples[len(samples) // 2] if len(samples) % 2 else sum(samples[len(samples) // 2 - 1:len(samples) // 2 + 1]) / 2
        spread = {"min_ms": samples[0], "max_ms": samples[-1]}
        if config["mode"] == "profiler_guided":
            profile = Profiler(harness, spec, config).collect(built["binary"], original["source_hash"],
                store.round_dir(name) / "profile", context=config["profiling"].get("collect_systems", True))
            state["device"] = profile.get("device")
        entry = {"round": 0, "name": name, "strategies": [], "base_round": None, "correct": True, "attempts": 0,
                 "summary": "Original seed kernel.", "error": None, "ms": ms, "speedup_vs_baseline": 1.0,
                 "source_dir": str(source), "source_hash": original["source_hash"], "binary": built["binary"]}
        state["rounds"], state["best"], state["round"] = [], 0, 0
        _publish(store, state, entry, (source / spec["editable_paths"][0]).read_text(),
                 _correctness({"build": "passed", "cases": "passed", "heldout": None, "sanitizer": sanitized["status"]}),
                 {"case": first, "ms": ms, **spread, "baseline_ms": ms, "speedup_vs_baseline": 1.0})
        state.update(status="baseline_complete", baseline_ready=True, reason="Original validated and measured")
    except Exception as exc:
        state.update(status="failed", reason=str(exc))
    finally:
        state["usage"] = budget.snapshot()
        store.save_state(state)
        report(store.root)
    return store.root


def _round(store, state, model, guidance, harness, budget, environment):
    config, spec = state["config"], state["spec"]
    number = state["round"] + 1
    store.discard_round(number)
    work = store.work_dir(number)
    work.mkdir(parents=True)
    profiled = config["mode"] == "profiler_guided"
    prompt_root = store.root / "internal/prompts"
    device = state.get("device")
    tools = RoundTools(store, state, budget)
    correct_rounds = sorted(entry["round"] for entry in state["rounds"] if entry.get("correct"))

    def failed(strategies, base, summary, error, code=None, attempts=0, correctness=None):
        _reject(store, state, number, strategies, base, summary, error, code, attempts, correctness)

    # RLM agents: one persistent sandboxed kernel each, closed when the round ends.
    with ExitStack() as cleanup:
        finder_rlm = fixer_rlm = None
        if rlm_enabled(config):
            from . import rlm
            finder_rlm, fixer_rlm = rlm.agents(store, state, model, guidance, harness, tools, work, number, profiled,
                                               correct_rounds, lambda role, name: _prompt(role, name, prompt_root))
            cleanup.callback(finder_rlm.close)
            cleanup.callback(fixer_rlm.close)

        # 1. Finder: which round to build on and which strategies to apply.
        def finder_check(answer, *_):
            if not isinstance(answer, dict) or set(answer) != {"base_round", "strategies"}:
                raise ValueError('Return a JSON object with exactly the keys "base_round" and "strategies"')
            if type(answer["base_round"]) is not int or answer["base_round"] not in correct_rounds:
                raise ValueError(f"base_round must be the number of a correct round: {correct_rounds}")
            guidance.selection(answer["strategies"])
            return True

        budget.model_context = {"round": number, "agent": "finder"}
        task = messages.finder_message(state, environment, device)
        if finder_rlm is not None:
            found = finder_rlm.ask(_prompt("finder", "input_rlm.md", prompt_root).rstrip() + "\n\n" + task, finder_check)
            finder_rlm.close()
        else:
            finder = build_agent("finder", model, tools.for_role("finder", profiled), finder_check, config,
                                 prompt_root=prompt_root, guidance=guidance)
            found = run_agent(finder, "finder", task, prompt_root=prompt_root,
                              on_trace=lambda trace: write_json(work / "finder_trace.json", trace))
        if found["state"] != "success":
            error = "Finder did not return a valid selection within its step limit"
            return failed([], None, error, error)
        base, strategies = found["output"]["base_round"], found["output"]["strategies"]
        base_entry = next(entry for entry in state["rounds"] if entry["round"] == base)
        previous = {"code": (Path(base_entry["source_dir"]) / spec["editable_paths"][0]).read_text()}

        # 2. Fixer: the whole kernel plus a summary, repaired until it passes or repairs run out.
        def fixer_check(answer, *_):
            if not isinstance(answer, dict) or set(answer) != {"kernel", "summary"}:
                raise ValueError('Return a JSON object with exactly the keys "kernel" and "summary"')
            for key in ("kernel", "summary"):
                if not isinstance(answer[key], str) or not answer[key].strip():
                    raise ValueError(f'"{key}" must be a nonempty string')
            if len(answer["kernel"]) > MAX_KERNEL_CHARS:
                raise ValueError(f'"kernel" is longer than {MAX_KERNEL_CHARS} characters')
            if answer["kernel"].strip() == previous["code"].strip():
                raise ValueError("The kernel is identical to the code you were asked to change; change it")
            return True

        budget.model_context = {"round": number, "agent": "fixer"}
        if fixer_rlm is not None:
            def ask_fixer(message, repair=False):
                task = _prompt("fixer", "repair_input_rlm.md" if repair else "input_rlm.md", prompt_root)
                return fixer_rlm.ask(task.rstrip() + "\n\n" + message, fixer_check, repair=repair)
        else:
            fixer = build_agent("fixer", model, tools.for_role("fixer", profiled), fixer_check, config,
                                prompt_root=prompt_root, guidance=guidance)
            save = lambda trace: write_json(work / "fixer_trace.json", trace)

            def ask_fixer(message, repair=False):
                return run_agent(fixer, "fixer", message, repair=repair, prompt_root=prompt_root, on_trace=save)
        trace = ask_fixer(messages.fixer_message(state, environment, device, base, strategies))
        max_repairs = config["limits"]["max_repairs"]
        answer, result, attempt = None, None, 0
        while trace["state"] == "success":
            answer, attempt = trace["output"], attempt + 1
            result = _check(store, harness, state, number, attempt, answer["kernel"])
            previous["code"] = answer["kernel"]
            if result["correct"] or attempt > max_repairs:
                break
            trace = ask_fixer(messages.repair_message(result["correctness"]["error"], attempt, max_repairs - attempt),
                              repair=True)
        if answer is None:
            error = "Fixer did not return a valid answer within its step limit"
            return failed(strategies, base, error, error)
        if not result["correct"]:
            error = result["correctness"]["error"]
            if trace["state"] != "success":
                error += "\n(Fixer did not return a repair within its step limit.)"
            return failed(strategies, base, answer["summary"], error, answer["kernel"], attempt, result["correctness"])

        # 3. Correct: time against round 0 and profile.
        _accept(store, state, harness, number, strategies, base, attempt, answer["kernel"], answer["summary"], result)


def persistent_finder(config: dict) -> bool:
    return rlm_enabled(config) and bool(config["rlm"].get("persistent_finder"))


def _round_persistent(store, state, model, guidance, harness, budget, environment, holder: dict):
    """A two_agent round with `rlm.persistent_finder`: the run's one Finder plans it, a new Fixer carries it out.

    Finder returns {"base_round", "strategies", "instructions"} and, from the second round on, is told how the
    round it planned went. `holder` keeps the Finder between rounds; optimize() closes it.
    """
    from . import rlm
    config, spec = state["config"], state["spec"]
    number = state["round"] + 1
    store.discard_round(number)
    work = store.work_dir(number)
    work.mkdir(parents=True)
    prompt_root = store.root / "internal/prompts"
    device = state.get("device")
    tools = RoundTools(store, state, budget)
    correct_rounds = sorted(entry["round"] for entry in state["rounds"] if entry.get("correct"))

    # 1. Finder: the same agent every round.
    budget.model_context = {"round": number, "agent": "finder"}
    finder, restored = holder.get("finder"), None
    if finder is None:
        directory = store.root / "internal/finder"
        session = 1 + len(list(directory.glob("session_*.json")))
        session_trace = directory / f"session_{session:02d}.json"

        def save(trace):
            # The whole conversation, and this round's part of it where the viewer looks for Finder's trace.
            write_json(session_trace, trace)
            steps = trace["steps"][holder["start"]:]
            if holder["start"]:
                steps = [{"task": None, "repair": False,
                          "message": "(Finder continues its conversation from the earlier rounds.)"}] + steps
            write_json(holder["round_trace"], {**trace, "steps": steps, "session": session_trace.name})

        holder.update(start=0, round_trace=work / "finder_trace.json")
        finder = holder["finder"] = rlm.persistent_finder(
            store, state, model, guidance, harness, tools, directory / f"session_{session:02d}",
            _prompt("finder", "system_rlm_persistent.md", prompt_root), session, save)
        previous = directory / f"session_{session - 1:02d}"
        if previous.with_suffix(".json").is_file() and (previous / "finder_workspace").is_dir():
            # A resumed run: the earlier Finder's conversation, files and Python variables.
            restored = finder.continue_from(previous, json.loads(previous.with_suffix(".json").read_text()))
            store.event("finder_continued", session=session, turns=restored["turns"],
                        variables=len(restored["variables"]), error=restored["error"])
    holder.update(start=len((finder.trace or {}).get("steps", [])), round_trace=work / "finder_trace.json")
    if finder.history:
        last = state["rounds"][-1]
        errors = []
        for path in sorted(store.work_dir(last["round"]).glob("attempt-*/check.json")):
            check = json.loads(path.read_text())
            if not check.get("correct"):
                errors.append(check["correctness"].get("error") or "")
        task = messages.finder_outcome_message(state, errors)
        if restored is not None:
            task = ("The run continues in the same conversation. " +
                    ("Your Python variables and files are restored." if not restored["error"] else
                     "Your files are restored, but your Python variables could not be; define what you need again.")
                    + "\n\n" + task)
    else:
        task = (_prompt("finder", "input_rlm_persistent.md", prompt_root).rstrip() + "\n\n" +
                messages.finder_message(state, environment, device))

    def finder_check(answer, *_):
        if not isinstance(answer, dict) or set(answer) != {"base_round", "strategies", "instructions"}:
            raise ValueError('Return a JSON object with exactly the keys "base_round", "strategies" and "instructions"')
        if type(answer["base_round"]) is not int or answer["base_round"] not in correct_rounds:
            raise ValueError(f"base_round must be the number of a correct round: {correct_rounds}")
        names = answer["strategies"]  # Catalog headings or the Finder's own new strategies.
        if not isinstance(names, list) or not 1 <= len(names) <= 6 or any(
                not isinstance(name, str) or not name.strip() or len(name) > 60 for name in names):
            raise ValueError("strategies must be 1 to 6 nonempty names of at most 60 characters")
        if len({name.strip().lower() for name in names}) != len(names):
            raise ValueError("Duplicate strategy names are not allowed")
        if not isinstance(answer["instructions"], str) or not answer["instructions"].strip():
            raise ValueError('"instructions" must be a nonempty string')
        if len(answer["instructions"]) > rlm.MAX_INSTRUCTION_CHARS:
            raise ValueError(f'"instructions" is longer than {rlm.MAX_INSTRUCTION_CHARS} characters')
        return True

    finder.new_task()
    found = finder.ask(task, finder_check)
    if found["state"] != "success":
        error = "Finder did not return a valid selection within its step limit"
        return _reject(store, state, number, [], None, error, error)
    base, strategies = found["output"]["base_round"], found["output"]["strategies"]
    instructions = found["output"]["instructions"]
    (work / "finder_instructions.md").write_text(instructions, encoding="utf-8")
    base_entry = next(entry for entry in state["rounds"] if entry["round"] == base)
    previous_code = {"code": (Path(base_entry["source_dir"]) / spec["editable_paths"][0]).read_text()}

    # 2. Fixer: new this round; repaired until its kernel passes or repairs run out.
    def fixer_check(answer, *_):
        if not isinstance(answer, dict) or set(answer) != {"kernel", "summary"}:
            raise ValueError('Return a JSON object with exactly the keys "kernel" and "summary"')
        for key in ("kernel", "summary"):
            if not isinstance(answer[key], str) or not answer[key].strip():
                raise ValueError(f'"{key}" must be a nonempty string')
        if len(answer["kernel"]) > MAX_KERNEL_CHARS:
            raise ValueError(f'"kernel" is longer than {MAX_KERNEL_CHARS} characters')
        if answer["kernel"].strip() == previous_code["code"].strip():
            raise ValueError("The kernel is identical to the code you were asked to change; change it")
        return True

    budget.model_context = {"round": number, "agent": "fixer"}
    fixer = rlm.instructed_fixer(store, state, model, guidance, harness, tools, work,
                                 _prompt("fixer", "system_rlm_instructed.md", prompt_root), number, base)
    try:
        def ask_fixer(message, repair=False):
            name = "repair_input_rlm.md" if repair else "input_rlm_instructed.md"
            return fixer.ask(_prompt("fixer", name, prompt_root).rstrip() + "\n\n" + message, fixer_check, repair=repair)

        trace = ask_fixer(messages.fixer_message(state, environment, device, base, strategies, instructions))
        max_repairs = config["limits"]["max_repairs"]
        answer, result, attempt = None, None, 0
        while trace["state"] == "success":
            answer, attempt = trace["output"], attempt + 1
            result = _check(store, harness, state, number, attempt, answer["kernel"])
            previous_code["code"] = answer["kernel"]
            if result["correct"] or attempt > max_repairs:
                break
            trace = ask_fixer(messages.repair_message(result["correctness"]["error"], attempt, max_repairs - attempt),
                              repair=True)
    finally:
        fixer.close()
    if answer is None:
        error = "Fixer did not return a valid answer within its step limit"
        return _reject(store, state, number, strategies, base, error, error)
    if not result["correct"]:
        error = result["correctness"]["error"]
        if trace["state"] != "success":
            error += "\n(Fixer did not return a repair within its step limit.)"
        return _reject(store, state, number, strategies, base, answer["summary"], error, answer["kernel"], attempt,
                       result["correctness"])
    _accept(store, state, harness, number, strategies, base, attempt, answer["kernel"], answer["summary"], result)


def report_strategies(store, state, model, guidance, budget) -> Path:
    """After the rounds: the agent that planned the run lists the strategies its fastest kernel uses.

    The agent's conversation, files and Python variables are continued in one more session, so it answers from what
    it did. The controller adds the measured results. Writes learned_strategies.json and .md in the run folder.
    """
    from . import rlm
    config = state["config"]
    role = "single_agent" if config.get("method", "two_agent") == "single_agent" else "finder"
    directory = store.root / "internal" / role
    sessions = sorted(directory.glob("session_*.json"))
    if not sessions:
        raise ValueError(f"This run has no saved {role} conversation to continue")
    prompt_root = store.root / "internal/prompts"
    system = "system_rlm.md" if role == "single_agent" else "system_rlm_persistent.md"
    tools = RoundTools(store, state, budget)
    number = len(sessions) + 1
    session_trace = directory / f"session_{number:02d}.json"
    rounds = {entry["round"]: entry for entry in state["rounds"]}
    best = state["rounds"][state["best"]]
    catalog = list(guidance.catalog)

    def check(answer, *_):
        seen = set()
        for item in answer["strategies"]:
            name = item["name"].strip().lower()
            if name in seen:
                raise ValueError(f'The strategy "{item["name"]}" is listed twice')
            seen.add(name)
            entry = rounds.get(item["introduced_in_round"])
            if entry is None or not entry.get("correct") or entry["round"] == 0:
                raise ValueError(f'introduced_in_round {item["introduced_in_round"]} is not a correct optimization round')
            if entry["round"] > best["round"]:
                raise ValueError(f'introduced_in_round {entry["round"]} is after the fastest round {best["round"]}; '
                                 "list only what the fastest kernel uses")
        return True

    budget.model_context = {"round": state["round"], "agent": role}
    agent = rlm.RLMAgent(
        role, directory / f"session_{number:02d}", model, config, budget,
        [("read_kernel", tools.kernel_code, "Return the kernel file of a finished round (failed rounds too)."),
         ("read_summary", tools.read_summary, "Return a round's summary and its correctness and performance results.")],
        rlm.strategies_schema(catalog), guidance.system_prompt(_prompt(role, system, prompt_root)), number,
        on_trace=lambda trace: write_json(session_trace, trace), run_id=f"{role}-strategies-{number:02d}")
    try:
        restored = agent.continue_from(sessions[-1].with_suffix(""), json.loads(sessions[-1].read_text()))
        store.event("strategies_report_started", role=role, session=number, turns=restored["turns"],
                    variables=len(restored["variables"]), error=restored["error"])
        task = rlm.STRATEGIES_TASK.format(best=best["round"], speedup=f"{best['speedup_vs_baseline']:.3f}x",
                                          limit=rlm.MAX_REPORTED_STRATEGIES)
        trace = agent.ask(task, check)
    finally:
        agent.close()
    if trace["state"] != "success":
        raise RuntimeError(f"The {role} did not return a valid strategy list ({trace.get('error') or trace['state']})")

    def measured(entry):
        return {"round": entry["round"], "ms": entry.get("ms"), "speedup_vs_baseline": entry.get("speedup_vs_baseline")}

    strategies = [{**item, "in_catalog": item["catalog_entry"] != "new",
                   "introduced_round_result": measured(rounds[item["introduced_in_round"]])}
                  for item in trace["output"]["strategies"]]
    report_data = {"benchmark": state["spec"]["id"], "fastest_round": measured(best), "written_by": role,
                   "catalog": catalog, "strategies": strategies}
    path = store.root / "learned_strategies.json"
    write_json(path, report_data)
    lines = [f"# Strategies in the fastest kernel of {state['spec']['id']}", "",
             f"Fastest kernel: round {best['round']}, {best['ms']:.4g} ms, {best['speedup_vs_baseline']:.2f}x over round 0. "
             f"Written by the {role.replace('_', ' ')} after the last round.", ""]
    for index, item in enumerate(strategies, 1):
        origin = f"catalog: {item['catalog_entry']}" if item["in_catalog"] else "new, not in the catalog"
        first = item["introduced_round_result"]
        lines += [f"## {index}. {item['name']} ({origin})", "",
                  f"- **Profiling signature:** {item['profiling_signature']}",
                  f"- **Fix:** {item['fix']}",
                  f"- **Why it helps:** {item['why_it_helps']}",
                  f"- **First used in round {first['round']}:** {first['ms']:.4g} ms, {first['speedup_vs_baseline']:.2f}x over round 0", ""]
    (store.root / "learned_strategies.md").write_text("\n".join(lines), encoding="utf-8")
    store.event("strategies_report", strategies=len(strategies), new=sum(not item["in_catalog"] for item in strategies))
    return path


def strategies(output: Path) -> Path:
    """`memopt strategies --run`: write the strategy list of a run whose rounds are finished."""
    store = ArtifactStore(output)
    state = store.load_state()
    _require_runner(state)
    if not rlm_enabled(state["config"]) or state["round"] < 1:
        raise ValueError("The strategy list needs a finished RLM run (single_agent, or two_agent with persistent_finder)")
    budget, _ = _attach(store, state)
    try:
        guidance = load_guidance(store.root, state["strategy_guidance"])
        model = budget.guard_model(create_model(state["config"]))
        return report_strategies(store, state, model, guidance, budget)
    finally:
        state["usage"] = budget.snapshot()
        store.save_state(state)


def _failed_stage(correctness: dict) -> str | None:
    return next((stage for stage in ("build", "cases", "heldout", "sanitizer") if correctness.get(stage) == "failed"), None)


class _SingleAgentSession:
    """Controller side of one single-agent conversation: each submission is checked, and rounds close
    on a correct kernel or after 1 + max_repairs failures in a row."""

    def __init__(self, store, state, harness, budget, guidance, session: int):
        self.store, self.state, self.harness, self.budget, self.guidance = store, state, harness, budget, guidance
        self.config = state["config"]
        self.limit = 1 + self.config["limits"]["max_repairs"]
        self.editable = state["spec"]["editable_paths"][0]
        self.trace_path = store.root / "internal/single_agent" / f"session_{session:02d}.json"
        self.agent, self.attempt, self.last = None, 0, None
        self.bounds = {}  # round number -> [first trace step, end step or None]
        self.submitted = {self.code(0).strip()}
        self.open_round()

    def code(self, number: int) -> str:
        entry = next(entry for entry in self.state["rounds"] if entry["round"] == number)
        return (Path(entry["source_dir"]) / self.editable).read_text()

    @property
    def number(self) -> int:
        return self.state["round"] + 1

    def done(self) -> bool:
        return self.state["round"] >= self.config["limits"]["max_rounds"]

    def steps(self) -> int:
        return len((self.agent.trace or {}).get("steps", [])) if self.agent else 0

    def open_round(self):
        if self.done():
            return
        number = self.number
        self.store.discard_round(number)
        self.store.work_dir(number).mkdir(parents=True)
        self.attempt, self.last = 0, None
        self.budget.model_context = {"round": number, "agent": "single_agent"}
        self.bounds[number] = [self.steps(), None]

    def close_round(self, number: int):
        self.bounds[number][1] = self.steps()
        self.open_round()

    def profile(self, entry: dict):
        path = self.store.round_dir(entry["name"]) / "profile/summary.json"
        return agent_profile(json.loads(path.read_text()), entry["round"]) if path.is_file() else None

    def submit(self, kernel: str, summary: str, strategies: list[str]) -> str:
        self.budget.check()
        if self.done():
            raise ValueError("All rounds are finished; no more submissions are accepted")
        if rlm_enabled(self.config):  # Catalog headings or the agent's own new strategies.
            if not 1 <= len(strategies) <= 6 or any(not name.strip() or len(name) > 60 for name in strategies):
                raise ValueError("strategies must be 1 to 6 nonempty names of at most 60 characters")
            if len({name.strip().lower() for name in strategies}) != len(strategies):
                raise ValueError("Duplicate strategy names are not allowed")
        else:
            strategies = self.guidance.selection(strategies) if show_catalog(self.config) else free_labels(strategies)
        if not kernel.strip() or not summary.strip():
            raise ValueError('"kernel" and "summary" must be nonempty strings')
        if len(kernel) > MAX_KERNEL_CHARS:
            raise ValueError(f'"kernel" is longer than {MAX_KERNEL_CHARS} characters')
        if kernel.strip() in self.submitted:
            raise ValueError("This exact kernel was already submitted (or is the original); change it")
        self.submitted.add(kernel.strip())
        number = self.number
        self.attempt += 1
        result = _check(self.store, self.harness, self.state, number, self.attempt, kernel)
        self.last = {"kernel": kernel, "summary": summary, "strategies": strategies, "result": result}
        if result["correct"]:
            entry = _accept(self.store, self.state, self.harness, number, strategies, None, self.attempt,
                            kernel, summary, result)
            best = self.state["rounds"][self.state["best"]]
            reply = {"result": "correct", "round": number, "name": entry["name"], "ms": entry["ms"],
                     "speedup_vs_baseline": entry["speedup_vs_baseline"],
                     "fastest_round": {"round": best["round"], "speedup_vs_baseline": best["speedup_vs_baseline"]}}
            if self.config["mode"] == "profiler_guided" and rlm_enabled(self.config):
                reply["profile"] = f"Not profiled yet. Call profile_kernel({number}) to profile this round."
            elif self.config["mode"] == "profiler_guided":
                reply["profile"] = self.profile(entry) or "Profiling was unavailable for this kernel."
            self.close_round(number)
        else:
            error = result["correctness"]["error"]
            reply = {"result": "failed", "round": number, "failed_check": _failed_stage(result["correctness"]),
                     "error": error}
            if self.attempt >= self.limit:
                _reject(self.store, self.state, number, strategies, None, summary, error, kernel,
                        self.attempt, result["correctness"])
                reply["round_closed"] = f"Round {number} failed {self.limit} times in a row and is closed as failed."
                self.close_round(number)
            else:
                reply["attempts_left_in_round"] = self.limit - self.attempt
        reply["rounds_left"] = self.config["limits"]["max_rounds"] - self.state["round"]
        if self.done():
            reply["note"] = "That was the last round; the run is complete."
        return json.dumps(reply, indent=1)

    def on_text(self, truncated: bool) -> str:
        reason = "Your reply was cut off at the output limit." if truncated else "Your reply had no tool call."
        return (f"{reason} Nothing was submitted. Call submit_kernel with the complete kernel, a summary and the "
                f"strategies. Round {self.number} of {self.config['limits']['max_rounds']}, "
                f"{self.limit - self.attempt} attempts left in this round.")

    def save_trace(self, trace: dict):
        write_json(self.trace_path, trace)
        total = len(trace["steps"])
        for number, (start, end) in self.bounds.items():
            if end is not None and end != total:
                continue  # Closed earlier; its slice is final.
            steps = trace["steps"][start:end]
            if start:
                steps = [{"task": None, "repair": False,
                          "message": f"(This round continues the conversation of round {number - 1}.)"}] + steps
            usage = {key: sum((step.get("token_usage") or {}).get(key, 0) for step in steps)
                     for key in ("input_tokens", "output_tokens", "total_tokens")}
            closed = end is not None
            write_json(self.store.work_dir(number) / "single_agent_trace.json",
                       {**{k: v for k, v in trace.items() if k != "steps"}, "steps": steps, "token_usage": usage,
                        "state": "success" if closed else trace["state"], "output": None,
                        "session": self.trace_path.name, "session_steps": [start, end]})

    def finish(self, trace: dict):
        """After the conversation ends: record an unfinished round if the agent stopped early."""
        if self.done():
            return
        if self.attempt:
            last = self.last
            error = last["result"]["correctness"]["error"] + "\n(The agent stopped before the round ended.)"
            _reject(self.store, self.state, self.number, last["strategies"], None, last["summary"], error,
                    last["kernel"], self.attempt, {**last["result"]["correctness"], "error": error})
        reason = "step limit" if trace["state"] == "max_steps_error" else trace["state"]
        raise RuntimeError(f"The single agent stopped ({reason}) after {self.state['round']} of "
                           f"{self.config['limits']['max_rounds']} rounds")


def _single_agent(store, state, model, guidance, harness, budget, environment):
    config = state["config"]
    session_number = 1 + len(list((store.root / "internal/single_agent").glob("session_*.json")))
    session = _SingleAgentSession(store, state, harness, budget, guidance, session_number)
    profiled = config["mode"] == "profiler_guided"
    tool = Tool("submit_kernel", "Submit a complete kernel. The controller builds and checks it; a correct kernel "
                f"is timed against round 0{' and profiled' if profiled else ''}, and the result is returned.",
                Submission if show_catalog(config) else FreeSubmission, session.submit)
    prompt_root = store.root / "internal/prompts"
    if rlm_enabled(config):
        return _single_agent_rlm(store, state, model, guidance, harness, budget, environment, session,
                                 session_number, prompt_root)
    if show_catalog(config):
        agent = build_agent("single_agent", model, [tool], lambda *_: False, config, prompt_root=prompt_root,
                            guidance=guidance)
    else:  # No catalog: a system prompt without it, and the agent names its own strategies.
        agent = build_agent("single_agent", model, [tool], lambda *_: False, config, prompt_root=prompt_root,
                            system="system_no_catalog.md" if profiled else "system_no_catalog_no_profile.md")
    agent.should_stop, agent.on_text, agent.full_inputs = session.done, session.on_text, False
    session.agent = agent
    best = state["rounds"][state["best"]]
    message = messages.single_agent_message(state, environment, state.get("device"), session.code(best["round"]),
                                            session.profile(best), session.limit)
    trace = run_agent(agent, "single_agent", message, prompt_root=prompt_root, on_trace=session.save_trace)
    session.finish(trace)


def _single_agent_rlm(store, state, model, guidance, harness, budget, environment, session, session_number, prompt_root):
    """single_agent with rlm.enabled: the same session, with submit_kernel called from a sandboxed IPython kernel."""
    from . import rlm
    config = state["config"]
    work = store.root / "internal/single_agent" / f"session_{session_number:02d}"
    agent = rlm.single_agent(store, state, model, guidance, harness, RoundTools(store, state, budget), session, work,
                             _prompt("single_agent", "system_rlm.md", prompt_root), session_number)
    session.agent = agent

    def check(_answer):
        # At the turn limit the agent can no longer submit, so its answer is accepted and the run ends there.
        if not session.done() and not agent.finalizing:
            left = config["limits"]["max_rounds"] - state["round"]
            raise ValueError(f"{left} rounds are left. Keep optimizing and submitting kernels; write answer.json "
                             "only after the last round.")

    best = state["rounds"][state["best"]]
    left = config["limits"]["max_rounds"] - state["round"]
    previous = work.parent / f"session_{session_number - 1:02d}"
    previous_trace = work.parent / f"session_{session_number - 1:02d}.json"
    try:
        if previous_trace.is_file() and (previous / "single_agent_workspace").is_dir():
            # A resumed run continues the earlier conversation: its messages, files and Python variables.
            restored = agent.continue_from(previous, json.loads(previous_trace.read_text()))
            session.bounds[session.number][0] = session.steps()
            store.event("single_agent_continued", session=session_number, turns=restored["turns"],
                        variables=len(restored["variables"]), error=restored["error"])
            variables = ("Your Python variables and files are restored." if not restored["error"] else
                         "Your files are restored, but your Python variables could not be; define what you need again.")
            task = (f"The run continues: {left} more rounds are available, starting with round {state['round'] + 1}. "
                    f"This is the same conversation. {variables} The fastest correct round so far is round "
                    f"{best['round']} ({best['speedup_vs_baseline']:.3f}x). Keep optimizing and submitting kernels. "
                    "answer.json was removed: write it again only after the last round.")
        else:
            # No profile in the task: the agent profiles rounds on demand with profile_kernel.
            task = (_prompt("single_agent", "input_rlm.md", prompt_root).rstrip() + "\n\n" +
                    messages.single_agent_message(state, environment, state.get("device"),
                                                  session.code(best["round"]), None, session.limit))
        trace = agent.ask(task, check)
    finally:
        agent.close()
    if trace["state"] == "success" and not session.done():
        trace = {**trace, "state": "max_steps_error"}  # Stopped by the turn limit, not by finishing the rounds.
    session.finish(trace)


def optimize(spec: dict | None, config: dict | None, output: Path, resume=False, max_rounds: int | None = None) -> Path:
    """With resume, max_rounds raises the frozen round limit, so a completed run continues with more rounds."""
    store = ArtifactStore(output)
    if not resume:
        baseline(spec, config, store.root)
    state = store.load_state()
    if resume:
        _require_runner(state)
        if not state.get("baseline_ready"):
            baseline(None, None, store.root, resume=True)
            state = store.load_state()
        if max_rounds is not None:
            if max_rounds < state["round"]:
                raise ValueError(f"max_rounds {max_rounds} is below the {state['round']} rounds already finished")
            state["config"]["limits"]["max_rounds"] = max_rounds
            if state["status"] == "complete":
                state["status"] = "running"
            store.save_state(state)
            store.metadata(state["spec"], state["config"])
    if state["status"] in {"complete", "stopped"} or not state.get("baseline_ready"):
        return store.root
    config = state["config"]
    budget, harness = _attach(store, state)
    finder_holder: dict = {}  # The run's one Finder with rlm.persistent_finder.
    try:
        guidance = load_guidance(store.root, state["strategy_guidance"])
        for entry in state["rounds"]:
            if entry.get("correct") and source_hash(Path(entry["source_dir"])) != entry["source_hash"]:
                raise RuntimeError(f"Saved source of {entry['name']} changed; cannot resume")
        model = budget.guard_model(create_model(config))
        environment = json.loads(store.environment_path.read_text())
        state["status"] = "running"
        store.save_state(state)
        if config.get("method", "two_agent") == "single_agent":
            _single_agent(store, state, model, guidance, harness, budget, environment)
        while state["round"] < config["limits"]["max_rounds"]:
            if config.get("method") == "cudaforge":
                from .cudaforge import round_cudaforge
                round_cudaforge(store, state, model, harness, budget, environment, _check, _accept, _reject)
            elif persistent_finder(config):
                _round_persistent(store, state, model, guidance, harness, budget, environment, finder_holder)
            else:
                _round(store, state, model, guidance, harness, budget, environment)
        if rlm_enabled(config) and config["rlm"].get("report_strategies"):
            if finder_holder.get("finder") is not None:
                finder_holder.pop("finder").close()  # Its conversation continues in the reporting session.
            try:
                report_strategies(store, state, model, guidance, budget)
            except BudgetExceeded:
                raise
            except Exception as exc:  # The rounds are done; a missing report does not fail the run.
                store.event("strategies_report_failed", error=str(exc))
        state.update(status="complete", reason=f"Completed all {config['limits']['max_rounds']} optimization rounds")
    except BudgetExceeded as exc:
        state.update(status="stopped", reason=str(exc))
    except Exception as exc:
        # Preserve budget meaning through any wrapped transport errors.
        cause, seen = exc, set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(cause, BudgetExceeded):
                state.update(status="stopped", reason=str(cause))
                break
            cause = cause.__cause__ or cause.__context__
        else:
            state.update(status="failed", reason=str(exc))
    finally:
        if finder_holder.get("finder") is not None:
            finder_holder["finder"].close()
        state["usage"] = budget.snapshot()
        store.save_state(state)
        report(store.root)
    return store.root
