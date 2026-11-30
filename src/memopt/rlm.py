"""Finder and Fixer, or the single agent, as RLM agents (`rlm.enabled`).

A round works exactly as in two_agent mode: Finder picks a base round and strategies, Fixer
writes the kernel, the controller checks it and asks for repairs. What changes is how each
agent works. It is an RLM_Agent_Core agent with one model tool, `ipython`, which runs Python in
a persistent kernel confined by Landlock (no network, no files outside its workspace). Host
tools appear inside the kernel as `await read_kernel(3)`. The agent finishes by writing
`answer.json`, which must match its role's JSON Schema.

Finder can call `profile_kernel(round)`: the controller profiles that round with Nsight
Compute's full section set and source counters, saves `profile/profile.json` in the round
folder and copies it into Finder's workspace, so Finder loads it with `json.load` and
explores it in code instead of reading it into its context. Fixer only reads kernels.

With method single_agent there is one RLM agent for the whole run. It submits kernels from
IPython with `submit_kernel(kernel, summary, strategies)`, which runs the same checks and round
bookkeeping as the non-RLM single agent, and it can call `profile_kernel` too.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import time

import RLM_Agent_Core
from RLM_Agent_Core.config import KernelConfig, LimitsConfig, ModelConfig, RLMConfig, RuntimeConfig
from RLM_Agent_Core.core import RLMCore
from RLM_Agent_Core.kernel import RecoveryState
from RLM_Agent_Core.model import ModelResponse, ToolCall
from RLM_Agent_Core.tools import RunContext, ToolRegistry, ToolSpec

from .agents import RUNNER_VERSION, agent_steps
from .artifacts import write_json
from .budget import BudgetExceeded
from .profiling import Profiler

CORE_PROMPTS = Path(RLM_Agent_Core.__file__).with_name("runtime_prompts")
VALIDATION_RETRIES = 3  # Controller rejections of a schema-valid answer.json before the call fails.
MAX_KERNEL_CHARS = 200_000
MAX_INSTRUCTION_CHARS = 8000  # The persistent Finder's instructions to Fixer.


def enabled(config: dict) -> bool:
    return bool((config.get("rlm") or {}).get("enabled"))


def kernel_python(config: dict) -> Path:
    path = Path(os.path.expanduser(config["rlm"]["kernel_python"]))
    path = path if path.is_absolute() else Path.cwd() / path
    if not path.is_file():
        raise RuntimeError(f"RLM kernel interpreter not found: {path}. Create it with scripts/setup_rlm_kernel.sh")
    return path  # Not resolved: the venv's own python symlink selects the venv.


class _BudgetStop(BaseException):
    """Carries BudgetExceeded through RLMCore, which turns ordinary errors into failed results."""

    def __init__(self, error: BudgetExceeded):
        super().__init__(str(error))
        self.error = error


def _response(raw, rates: dict) -> ModelResponse:
    """Convert a LiteLLM response into RLMCore's response, keeping reasoning for replay."""
    choice = raw.choices[0]
    message = choice.message
    fields = message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else dict(message)
    calls = []
    for call in fields.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments") or "{}"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"_malformed": arguments}
        if not isinstance(arguments, dict):
            arguments = {"_malformed": arguments}
        calls.append(ToolCall(str(call.get("id") or f"call-{len(calls) + 1}"), str(function.get("name") or ""),
                              arguments))
    provider = fields.get("provider_specific_fields") or {}
    reasoning = fields.get("reasoning_content") or provider.get("reasoning_content")
    thinking = fields.get("thinking_blocks") or provider.get("thinking_blocks")
    usage = raw.usage
    tokens = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
              "total_tokens": usage.prompt_tokens + usage.completion_tokens}
    cost = (usage.prompt_tokens * rates["input_cost_per_million"]
            + usage.completion_tokens * rates["output_cost_per_million"]) / 1e6
    stop = choice.finish_reason or ("tool_calls" if calls else "stop")
    return ModelResponse(text=fields.get("content") or "", tool_calls=calls,
                         reasoning_content=reasoning if isinstance(reasoning, str) else None,
                         thinking_blocks=thinking if isinstance(thinking, list) else None,
                         usage=tokens, cost=cost, cost_source="memopt_rates", stop_reason=stop)


class MemoptModel:
    """RLMCore's model client, backed by memopt's guarded model.

    Every request goes through memopt's budget (call, cost and wall-time caps, retries) and its
    provider handling (DeepInfra route, Anthropic effort, streaming timeouts).
    """

    logger = None

    def __init__(self, model, config: dict, budget, on_response=None):
        self.model, self.rates, self.budget, self.on_response = model, config["model"], budget, on_response
        self.usage: list[dict] = []  # One entry per agent turn, in order.

    def complete(self, messages, tools, *, purpose="agent", max_output_tokens=None, turn=None):
        options = {"max_tokens": max_output_tokens} if max_output_tokens else {}
        if purpose == "compaction" and self.rates.get("reasoning_effort") not in (None, "none"):
            # Summaries have a small output cap; long reasoning would use it up before any summary text.
            options["reasoning_effort"] = "none"
        try:
            raw = self.model.generate(deepcopy(messages), tools=tools or None, **options)
        except BudgetExceeded as error:
            raise _BudgetStop(error) from error
        response = _response(raw, self.rates)
        if purpose != "compaction":
            # call_index matches the budget's llm_response event, which the viewer links to this turn.
            self.usage.append({"input_tokens": response.usage["prompt_tokens"],
                               "output_tokens": response.usage["completion_tokens"],
                               "total_tokens": response.usage["total_tokens"],
                               "call_index": self.budget.usage["llm_calls"]})
            if self.on_response:
                self.on_response(messages, response)
        return response


class RLMAgent:
    """One RLM agent (Finder or Fixer for one round, or the single agent for a run); its kernel lives until
    close()."""

    def __init__(self, role: str, work: Path, model, config: dict, budget, tools: list[tuple[str, object, str]],
                 schema: dict, system: str, round_number: int, cell_timeout: float | None = None, on_trace=None,
                 run_id: str | None = None):
        self.role, self.config = role, config
        self.trace: dict = {}  # The newest trace, also passed to on_trace each time it is written.
        self.on_trace = on_trace
        self.workspace = work / f"{role}_workspace"
        self.workspace.mkdir(parents=True)
        # Schema and prompts stay outside the workspace, where the agent cannot change them.
        schema_path = work / f"{role}_answer.schema.json"
        write_json(schema_path, schema)
        prompts = work / f"{role}_prompts"
        shutil.copytree(CORE_PROMPTS, prompts)
        (prompts / "system.txt").write_text(system, encoding="utf-8")
        self.trace_path = work / f"{role}_trace.json"
        self.client = MemoptModel(model, config, budget, on_response=self._live)
        settings, steps = config["model"], agent_steps(config, role)
        core_config = RLMConfig(
            ModelConfig(f"memopt/{settings['model_id']}", int(config["rlm"]["context_window"]),
                        max_output_tokens=settings.get("max_tokens"),
                        reasoning_effort=settings.get("reasoning_effort") or "none"),
            RuntimeConfig(self.workspace, schema_path, prompt_directory=prompts, kernel_python=kernel_python(config),
                          tool_concurrency=1),
            # A cell that calls profile_kernel waits for the whole Nsight Compute run.
            KernelConfig(cell_timeout_seconds=cell_timeout or float(config["timeouts"]["profile"]) + 120),
            LimitsConfig(soft_turn_limit=steps * 4 // 5 if steps > 4 else 0, hard_turn_limit=steps,
                         soft_cost_limit_usd=-1, show_cost_in_budget_suffix=False),
            run_id=run_id or f"round-{round_number:02d}", agent_id=role, role=role)
        registry = ToolRegistry()
        for name, handler, description in tools:
            registry.register(ToolSpec(name, handler, description, roles=frozenset({role})))
        self.core = RLMCore(core_config, registry=registry, model_client=self.client,
                            run_context=RunContext(role=role))
        self.history: list[dict] = []  # Conversation without the system message.
        self.repairs: set[str] = set()  # User messages that were Fixer repair requests.
        self.started = time.time()
        self.closed = False

    def ask(self, message: str, check, repair: bool = False) -> dict:
        """Run until answer.json passes the schema and `check`; return a two_agent-style trace."""
        if repair:
            self.repairs.add(message)
        for _ in range(1 + VALIDATION_RETRIES):
            (self.workspace / "answer.json").unlink(missing_ok=True)
            try:
                result = self.core.run([*self.history, {"role": "user", "content": message}])
            except _BudgetStop as stop:
                self._save("stopped", None, str(stop.error))
                raise stop.error from None
            self.history = result.messages[1:]
            if not result.ok:
                state = "max_steps_error" if result.stop_reason == "hard_turn_limit" else "failed"
                return self._save(state, None, result.error)
            try:
                check(result.answer)
            except ValueError as error:
                message = (f"The controller rejected answer.json: {error}\n"
                           "Correct answer.json, then reply with a short confirmation.")
                continue
            return self._save("success", result.answer, None)
        return self._save("failed", None, "The controller rejected answer.json too many times")

    def new_task(self) -> None:
        """Before another task for an agent that lives across rounds: a turn limit reached in an earlier task
        asked the agent to finish and switched its tools off; the new task starts with its tools and a full budget."""
        self.core._finalization_started = False
        self.core.broker._tools_enabled = True

    def continue_from(self, previous: Path, trace: dict) -> dict:
        """Continue an earlier session of this role instead of starting over.

        The new session gets the earlier conversation as its history, the files of the earlier
        workspace (profiles and anything the agent wrote), and the Python variables of the earlier
        kernel from its last checkpoint. Returns what was restored.
        """
        self.history = history_from_trace(trace)
        turns = sum(message.get("role") == "assistant" for message in self.history)
        # Earlier turns keep their place in the trace; their token counts stay with the earlier session.
        self.client.usage = [{"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "call_index": None}
                             for _ in range(turns)]
        old = previous / f"{self.role}_workspace"
        for item in old.iterdir():
            if item.name in {"attempt_artifacts", ".rlm_runtime", ".ipython", "answer.json"}:
                continue
            if item.is_dir():
                shutil.copytree(item, self.workspace / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, self.workspace / item.name)
        restored = {"turns": turns, "variables": [], "error": None}
        self.core.start()
        directories = sorted(old.glob(f"attempt_artifacts/*/{self.role}/checkpoints"))
        newest = sorted(directories[-1].glob("checkpoint-*.json"))[-1:] if directories else []
        if newest:
            # The sandboxed kernel reads only its own workspace, so the checkpoint is copied into it.
            core, manager = self.core, self.core.checkpoints
            manager.directory.mkdir(parents=True, exist_ok=True)
            for source in (newest[0], newest[0].with_suffix(".dill")):
                shutil.copy2(source, manager.directory / source.name)
            manifest = manager.latest_manifest()
            result = manager.restore(core.kernel, manifest)
            if result.state in {RecoveryState.CHECKPOINT_RESTORED, RecoveryState.CHECKPOINT_PARTIALLY_RESTORED}:
                restored["variables"] = list(result.restored)
                # Imported modules are not checkpointed; import them again under the same names.
                modules = [name for name in (manifest or {}).get("skipped") or [] if str(name).isidentifier()]
                if modules:
                    core.execute_cell("\n".join(f"try:\n    import {name}\nexcept Exception:\n    pass"
                                                for name in modules))
            else:
                restored["error"] = result.error or "no checkpoint could be restored"
        else:
            restored["error"] = "the earlier session left no checkpoint"
        self._save("running", None, None)
        return restored

    @property
    def finalizing(self) -> bool:
        """The turn limit was reached: host tools are off and the agent was asked to finish."""
        return self.core._finalization_started

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.core.close()

    def _live(self, messages, response) -> None:
        assistant = RLMCore._assistant_message(response)
        self._write("running", None, None, [*messages[1:], assistant])

    def _save(self, state: str, output, error: str | None) -> dict:
        return self._write(state, output, error, self.history)

    def _write(self, state, output, error, history) -> dict:
        trace = rlm_trace(self.core.system_prompt, history, self.client.usage, self.core._ipython_schema,
                          state=state, output=output, error=error, started=self.started, repairs=self.repairs)
        write_json(self.trace_path, trace)
        self.trace = trace
        if self.on_trace:
            self.on_trace(trace)
        return trace


def history_from_trace(trace: dict) -> list[dict]:
    """The conversation (without the system message) that an RLM trace was written from.

    A last assistant turn whose tool calls have no results (the session was killed mid-call) is dropped,
    since a conversation cannot continue from an unanswered tool call.
    """
    history: list[dict] = []
    for step in trace.get("steps", []):
        if step.get("step_number") is None:
            history.append({"role": "user", "content": step.get("message")})
            continue
        message = step.get("model_output_message")
        if not message:
            continue
        calls, results = message.get("tool_calls") or [], step.get("tool_results") or []
        if len(results) < len(calls):
            break
        history.append(message)
        history.extend({"role": "tool", "tool_call_id": result.get("tool_call_id"), "content": result.get("output")}
                       for result in results)
    return history


def rlm_trace(system: str, history: list[dict], usage: list[dict], tool_schema: dict, *, state: str,
              output, error: str | None, started: float, repairs: set[str] = frozenset()) -> dict:
    """The viewer's trace format (see agents.run_agent) built from an RLM conversation.

    After the task, a user message is a Fixer repair request, or feedback from the controller
    (a rejected answer.json) or the runtime (schema errors, finish-up notices).
    """
    steps, number = [], 0
    for message in history:
        role = message.get("role")
        if role == "user":
            content = message.get("content")
            later = any(step.get("step_number") is None for step in steps)
            steps.append({"task": None, "message": content, "repair": later and content in repairs,
                          **({"feedback": True} if later and content not in repairs else {})})
        elif role == "assistant":
            number += 1
            step = {"step_number": number, "model_output_message": message,
                    "model_output": message.get("content"), "tool_calls": message.get("tool_calls") or [],
                    "tool_results": []}
            if number == 1:
                first_user = next((m for m in history if m.get("role") == "user"), None)
                step["model_input_messages"] = [{"role": "system", "content": system},
                                                *([first_user] if first_user else [])]
            if number <= len(usage):
                entry = usage[number - 1]
                step["token_usage"] = {key: entry[key] for key in ("input_tokens", "output_tokens", "total_tokens")}
                if entry.get("call_index") is not None:
                    step["call_index"] = entry["call_index"]
            steps.append(step)
        elif role == "tool" and steps and steps[-1].get("step_number") is not None:
            steps[-1]["tool_results"].append({"tool_call_id": message.get("tool_call_id"), "name": "ipython",
                                              "output": message.get("content")})
    totals = {key: sum(entry[key] for entry in usage) for key in ("input_tokens", "output_tokens", "total_tokens")}
    trace = {"trace_version": 2, "runner": RUNNER_VERSION, "engine": "rlm", "state": state, "output": output,
             "tool_schemas": [tool_schema], "steps": steps, "token_usage": totals,
             "timing": {"start_time": started, "end_time": time.time(), "duration": time.time() - started}}
    if error:
        trace["error"] = error
    return trace


def finder_schema(correct_rounds: list[int], strategies: list[str]) -> dict:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "additionalProperties": False, "required": ["base_round", "strategies"],
            "properties": {
                "base_round": {"type": "integer", "enum": correct_rounds,
                               "description": "A correct round whose kernel Fixer edits."},
                "strategies": {"type": "array", "minItems": 1, "uniqueItems": True,
                               "items": {"type": "string", "enum": strategies},
                               "description": "Exact catalog strategy names, in priority order."}}}


def fixer_schema() -> dict:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "additionalProperties": False, "required": ["kernel", "summary"],
            "properties": {
                "kernel": {"type": "string", "minLength": 1, "maxLength": MAX_KERNEL_CHARS,
                           "description": "The complete kernel file."},
                "summary": {"type": "string", "minLength": 1,
                            "description": "What you changed and why, for later rounds."}}}


def profile_tool(store, state: dict, harness, tools, workspace: Path):
    """profile_kernel(round): full Nsight Compute profile of a correct round, as a workspace path."""
    def profile_kernel(round: int) -> str:
        entry = tools._round(round)
        if not entry.get("correct") or not entry.get("binary"):
            raise ValueError(f"Round {round} failed its checks, so it has no kernel to profile")
        target = store.round_dir(entry["name"]) / "profile" / "profile.json"
        if not target.is_file():
            tools.budget.check()
            Profiler(harness, state["spec"], state["config"]).collect_full(
                entry["binary"], entry["source_hash"], target.parent)
        local = workspace / "profiles" / f"round_{round:02d}.json"
        local.parent.mkdir(exist_ok=True)
        shutil.copyfile(target, local)
        return str(local.relative_to(workspace))
    return profile_kernel


def agents(store, state: dict, model, guidance, harness, tools, work: Path, number: int, profiled: bool,
           correct_rounds: list[int], prompt):
    """Build Finder and Fixer for one round. `prompt(role, name)` reads the run's prompt snapshot."""
    config = state["config"]
    read = ("read_kernel", tools.kernel_code, "Return the kernel file of a finished round (failed rounds too).")
    summary = ("read_summary", tools.read_summary,
               "Return Fixer's summary and the correctness and performance results of a round.")
    finder_tools = [read, summary]
    if profiled:
        finder_tools.append(("profile_kernel", profile_tool(store, state, harness, tools, work / "finder_workspace"),
                             "Profile a correct round with Nsight Compute's full set; return its JSON file's path."))
    finder = RLMAgent("finder", work, model, config, tools.budget, finder_tools,
                      finder_schema(correct_rounds, list(guidance.catalog)),
                      guidance.system_prompt(prompt("finder", "system_rlm.md")), number)
    fixer = RLMAgent("fixer", work, model, config, tools.budget, [read], fixer_schema(),
                     guidance.system_prompt(prompt("fixer", "system_rlm.md")), number)
    return finder, fixer


def persistent_finder_schema(strategies: list[str]) -> dict:
    """The Finder that lives for the whole run: the controller checks base_round against the current rounds."""
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "additionalProperties": False, "required": ["base_round", "strategies", "instructions"],
            "properties": {
                "base_round": {"type": "integer", "minimum": 0,
                               "description": "A correct round whose kernel Fixer edits."},
                "strategies": {"type": "array", "minItems": 1, "maxItems": 6, "uniqueItems": True,
                               "items": {"type": "string", "minLength": 1, "maxLength": 60},
                               "description": "In priority order: exact catalog strategy names ("
                                              + ", ".join(strategies) + "), or short names of strategies you created."},
                "instructions": {"type": "string", "minLength": 1, "maxLength": MAX_INSTRUCTION_CHARS,
                                 "description": "What Fixer must change in that kernel, specifically."}}}


def persistent_finder(store, state: dict, model, guidance, harness, tools, work: Path, system: str,
                      session_number: int, on_trace) -> RLMAgent:
    """One Finder for the whole run (`rlm.persistent_finder`): the same conversation and Python state every round."""
    config = state["config"]
    finder_tools = [
        ("read_kernel", tools.kernel_code, "Return the kernel file of a finished round (failed rounds too)."),
        ("read_summary", tools.read_summary,
         "Return Fixer's summary and the correctness and performance results of a round."),
    ]
    if config["mode"] == "profiler_guided":
        finder_tools.append(("profile_kernel", profile_tool(store, state, harness, tools, work / "finder_workspace"),
                             "Profile a correct round with Nsight Compute's full set; return its JSON file's path."))
    return RLMAgent("finder", work, model, config, tools.budget, finder_tools,
                    persistent_finder_schema(list(guidance.catalog)), guidance.system_prompt(system), session_number,
                    on_trace=on_trace, run_id=f"finder-session-{session_number:02d}")


def instructed_fixer(store, state: dict, model, guidance, harness, tools, work: Path, system: str, number: int,
                     base: int) -> RLMAgent:
    """A new Fixer for one round under a persistent Finder: it reads only the kernel it was assigned, and it can
    profile earlier correct rounds."""
    config = state["config"]

    def read_kernel(round) -> str:
        if round != base:
            raise ValueError(f"Finder assigned round {base}; only that round's kernel is readable")
        return tools.kernel_code(round)

    fixer_tools = [("read_kernel", read_kernel, "Return the kernel file of the round Finder assigned.")]
    if config["mode"] == "profiler_guided":
        fixer_tools.append(("profile_kernel", profile_tool(store, state, harness, tools, work / "fixer_workspace"),
                            "Profile a correct round with Nsight Compute's full set; return its JSON file's path."))
    return RLMAgent("fixer", work, model, config, tools.budget, fixer_tools, fixer_schema(),
                    guidance.system_prompt(system), number)


MAX_REPORTED_STRATEGIES = 10
STRATEGY_TEXT_CHARS = 1500


def strategies_schema(catalog: list[str]) -> dict:
    """The end-of-run report (`rlm.report_strategies`): the strategies the fastest kernel uses."""
    text = {"type": "string", "minLength": 1, "maxLength": STRATEGY_TEXT_CHARS}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "additionalProperties": False, "required": ["strategies"],
            "properties": {"strategies": {
                "type": "array", "minItems": 1, "maxItems": MAX_REPORTED_STRATEGIES,
                "items": {"type": "object", "additionalProperties": False,
                          "required": ["name", "profiling_signature", "fix", "why_it_helps", "catalog_entry",
                                       "introduced_in_round"],
                          "properties": {
                              "name": {"type": "string", "minLength": 1, "maxLength": 60,
                                       "description": "A short name, a few words."},
                              "profiling_signature": {**text, "description": "The measured values that show the problem this strategy solves."},
                              "fix": {**text, "description": "What the fastest kernel does in its code."},
                              "why_it_helps": {**text, "description": "The mechanism, in a sentence or two."},
                              "catalog_entry": {"type": "string", "enum": [*catalog, "new"],
                                                "description": "The catalog strategy this is, or \"new\" if the catalog has none."},
                              "introduced_in_round": {"type": "integer", "minimum": 1,
                                                      "description": "The correct round whose kernel first used it."}}}}}}


STRATEGIES_TASK = """The optimization rounds are over. The fastest correct kernel is round {best} ({speedup} vs the original kernel).

Read that kernel again with `await read_kernel({best})` and list the strategies its code uses. List what is in the code of that kernel as it stands, not ideas that were tried and dropped, and not the history of the run.

For each strategy give:

- `name`: a short name, a few words.
- `profiling_signature`: the measured values that show the problem this strategy solves, as you saw them in the profiles of this run.
- `fix`: what the kernel does in its code.
- `why_it_helps`: the mechanism, in a sentence or two.
- `catalog_entry`: the exact name of the catalog strategy this is, or "new" if the catalog has no such strategy.
- `introduced_in_round`: the correct round whose kernel first used it.

List each strategy once, the most important first, at most {limit}. Finish by writing answer.json as {{"strategies": [...]}} and replying with a short confirmation."""


def single_agent_schema() -> dict:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "additionalProperties": False, "required": ["summary"],
            "properties": {"summary": {"type": "string", "minLength": 1,
                                       "description": "What you tried, what worked and which round is fastest."}}}


def single_agent(store, state: dict, model, guidance, harness, tools, session, work: Path, system: str,
                 session_number: int) -> RLMAgent:
    """The single agent for a whole run. `session` is the loop's controller side: it checks submissions and
    opens and closes rounds."""
    config = state["config"]

    def submit_kernel(kernel, summary, strategies) -> dict:
        if not (isinstance(kernel, str) and isinstance(summary, str) and isinstance(strategies, list)
                and all(isinstance(name, str) for name in strategies)):
            raise ValueError("submit_kernel takes kernel (str), summary (str) and strategies (list of str)")
        return json.loads(session.submit(kernel, summary, strategies))

    agent_tools = [
        ("submit_kernel", submit_kernel, "Submit a complete kernel: it is built, checked and, if correct, timed."),
        ("read_kernel", tools.kernel_code, "Return the kernel file of a finished round (failed rounds too)."),
        ("read_summary", tools.read_summary, "Return the summary and the correctness and performance results of a round."),
    ]
    if config["mode"] == "profiler_guided":
        agent_tools.append(("profile_kernel", profile_tool(store, state, harness, tools, work / "single_agent_workspace"),
                            "Profile a correct round with Nsight Compute's full set; return its JSON file's path."))
    # One submit_kernel cell waits for the build, the checks and the timing of every performance case.
    timeouts, cases = config["timeouts"], len(state["spec"]["performance_cases"])
    cell_timeout = (timeouts["build"] + 3 * timeouts["check"] + 2 * cases * timeouts["timing"]
                    + timeouts["profile"] + 300)
    return RLMAgent("single_agent", work, model, config, tools.budget, agent_tools, single_agent_schema(),
                    guidance.system_prompt(system), session_number, cell_timeout=float(cell_timeout),
                    on_trace=session.save_trace, run_id=f"session-{session_number:02d}")
