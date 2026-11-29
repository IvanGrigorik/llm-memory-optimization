"""Minimal reusable RLM agent loop."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from .answer import AnswerContract, AnswerValidationResult
from .compaction import CompactionState, ConversationCompactor
from .config import RLMConfig
from .cost_budget import AgentCostBudget
from .events import EventLogger, sanitize
from .execution_stats import build_execution_stats
from .kernel import CellResult, CellState, KernelSession, RecoveryState
from .kernel_checkpoints import CheckpointManager, RestoreResult
from .model import ModelClient, ModelContextOverflow, ModelError, ipython_tool_schema
from .prompts import PromptStore
from .sandbox import ensure_workspace_directory
from .tool_broker import ToolBroker
from .tools import RunContext, ToolRegistry


@dataclass(frozen=True, slots=True)
class TurnBoundary:
    run_id: str
    agent_id: str
    role: str
    turn: int


@dataclass(frozen=True, slots=True)
class TurnBoundaryAction:
    messages: tuple[dict[str, Any], ...] = ()
    replacement_system_prompt: str | None = None


TurnBoundaryHook = Callable[
    [TurnBoundary],
    TurnBoundaryAction | list[dict[str, Any]],
]
SystemPromptRefreshHook = Callable[[TurnBoundary], str | None]


# This is the final value returned to StageRunner.
@dataclass(slots=True)
class AgentResult:
    ok: bool
    final_text: str | None
    turns: int
    messages: list[dict[str, Any]]
    stop_reason: str
    error: str | None = None
    report: dict[str, Any] = field(default_factory=dict)
    answer: Any = None
    answer_path: str | None = None


class RLMCore:
    """Coordinates one model, one persistent kernel, and one host tool broker."""

    def __init__(
        self,
        config: RLMConfig,
        *,
        registry: ToolRegistry | None = None,
        model_client: ModelClient | None = None,
        run_context: RunContext | None = None,
        kernel_factory: Callable[..., KernelSession] = KernelSession,
        kernel_bootstrap_code: str = "",
        artifact_root: Path | None = None,
        event_context: Mapping[str, Any] | None = None,
        agent_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        config.validate()
        self.config = config
        safe_run = _safe(config.run_id)
        safe_agent = _safe(config.agent_id)
        # Keep agent logs separate from temporary runtime files.
        self._canonical_artifacts = artifact_root is not None
        self.artifact_dir = (
            Path(artifact_root).resolve()
            if artifact_root is not None
            else config.runtime.workspace / "attempt_artifacts" / safe_run / safe_agent
        )
        self.runtime_dir = config.runtime.workspace / ".rlm_runtime" / safe_run / safe_agent
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.logger = EventLogger(
            self.artifact_dir / "events.jsonl",
            run_id=config.run_id,
            agent_id=config.agent_id,
            context=event_context,
            artifact_dir=(self.artifact_dir / "artifacts") if self._canonical_artifacts else None,
            spill_large_payloads=False,
        )
        self.prompts = PromptStore(config.runtime.prompt_directory, self.logger)
        self.prompts.validate_required()
        # The agent must write answer.json in this exact shape.
        self.answer_contract = AnswerContract(
            config.runtime.answer_schema, config.runtime.workspace, self.logger
        )
        self.system_prompt = self.prompts.render(
            "system.txt", answer_schema=self.answer_contract.canonical_schema
        )
        self.logger.append(
            "system_prompt_rendered",
            content=self.system_prompt,
            prompt_sha256=hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest(),
            schema_sha256=self.answer_contract.schema_sha256,
        )
        self.registry = registry if registry is not None else ToolRegistry()
        self.run_context = run_context or RunContext(role=config.role)
        # The sandbox reaches approved host tools through this private socket.
        self.broker = ToolBroker(
            self.runtime_dir / "broker.sock",
            self.registry,
            self.run_context,
            self.logger,
            self.prompts,
            concurrency=config.runtime.tool_concurrency,
        )
        self.model = model_client or ModelClient(config.model, self.logger)
        if model_client is not None and getattr(model_client, "logger", None) is None:
            model_client.logger = self.logger
        self.cost_budget = AgentCostBudget(
            config.limits.soft_cost_limit_usd,
            config.limits.show_cost_in_budget_suffix,
            self.logger,
        )
        self.compactor = ConversationCompactor(
            config.compaction,
            config.model,
            self.model,
            self.logger,
            self.prompts,
            self.cost_budget,
        )
        self.checkpoints = CheckpointManager(
            self.artifact_dir / "checkpoints",
            config.kernel,
            config.runtime,
            self.logger,
            self.prompts,
            run_id=config.run_id,
            agent_id=config.agent_id,
            excluded_names={spec.name for spec in self.broker.allowed_specs()},
        )
        self._kernel_factory = kernel_factory
        self._kernel_bootstrap_code = kernel_bootstrap_code
        self.kernel: KernelSession | None = None
        self._started = False
        self._recovery_cycles = 0
        self._finalization_started = False
        self._compaction_episode_id: str | None = None
        self._compaction_episode_passes = 0
        self._compaction_recursive_passes = 0
        self._ipython_schema = ipython_tool_schema(self.prompts.load("tools/ipython.txt"))
        metadata = sanitize(dict(agent_metadata or {}))
        if not isinstance(metadata, dict):
            metadata = {}
        context = sanitize(dict(event_context or {}))
        if not isinstance(context, dict):
            context = {}
        self._agent_state: dict[str, Any] = {
            **metadata,
            "agent_id": config.agent_id,
            "role": config.role,
            "run_id": config.run_id,
            "case_id": context.get("case_id"),
            "stage_id": context.get("stage_id"),
            "model": {
                "provider_model": config.model.provider_model,
                "reasoning_effort": config.model.reasoning_effort,
                "temperature": config.model.temperature,
                "max_output_tokens": config.model.max_output_tokens,
            },
            "enabled_tools": [spec.name for spec in self.broker.allowed_specs()],
            "status": "created",
            "created_at": datetime.now(UTC).isoformat(),
            "started_at": None,
            "finished_at": None,
            "turns": 0,
            "usage": {},
            "stop_reason": None,
            "answer_path": None,
            "answer_valid": False,
            "error": None,
        }
        self._agent_started = False
        if self._canonical_artifacts:
            self._write_agent_state()

    def start(self) -> None:
        if self._started:
            return
        self.runtime_dir = ensure_workspace_directory(self.config.runtime.workspace, self.runtime_dir)
        if not self._agent_started:
            started_at = datetime.now(UTC).isoformat()
            self._agent_started = True
            self._update_agent_state(status="running", started_at=started_at)
            self.logger.append(
                "agent.started",
                role=self.config.role,
                model=self.config.model.provider_model,
                enabled_tools=self._agent_state["enabled_tools"],
            )
        # Tools must be ready before the kernel loads their proxy functions.
        try:
            self.broker.start()
            self.kernel = self._start_kernel()
        except KeyboardInterrupt:
            self.broker.stop()
            self._update_agent_state(
                status="interrupted",
                finished_at=datetime.now(UTC).isoformat(),
                stop_reason="interrupted",
                error="execution interrupted by user",
            )
            self.logger.append(
                "agent.completed",
                status="interrupted",
                turns=0,
                stop_reason="interrupted",
                answer_path=None,
                error="execution interrupted by user",
            )
            raise
        except Exception as exc:
            self.broker.stop()
            self._update_agent_state(
                status="failed",
                finished_at=datetime.now(UTC).isoformat(),
                stop_reason="start_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            self.logger.append(
                "agent.completed",
                status="failed",
                turns=0,
                stop_reason="start_failed",
                answer_path=None,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self._started = True

    def _start_kernel(self) -> KernelSession:
        kernel = self._kernel_factory(
            self.config.runtime,
            self.config.kernel,
            self.runtime_dir,
            self.logger,
            self.prompts,
            bootstrap_code="\n\n".join(
                part for part in (self.broker.bootstrap_code(), self._kernel_bootstrap_code) if part
            ),
        )
        kernel.start()
        return kernel

    def close(self) -> None:
        try:
            if self.kernel:
                self.kernel.shutdown()
                self.kernel = None
            self.broker.stop()
        finally:
            self._started = False
            self.logger.close()

    def __enter__(self) -> "RLMCore":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _update_agent_state(self, **fields: Any) -> None:
        sanitized = sanitize(fields)
        if isinstance(sanitized, dict):
            self._agent_state.update(sanitized)
        if self._canonical_artifacts:
            self._write_agent_state()

    def _write_agent_state(self) -> None:
        _write_json(self.artifact_dir / "agent.json", self._agent_state)

    def execute_cell(self, code: str, cell_id: str | None = None) -> CellResult:
        self.start()
        assert self.kernel is not None
        cell_id = cell_id or f"cell-{uuid.uuid4().hex[:12]}"
        self.broker.activate_cell(cell_id)
        self.logger.append("cell_started", cell_id=cell_id, code_chars=len(code))
        try:
            result = self.kernel.execute(code, cell_id)
        finally:
            self.broker.expire_cell(cell_id)

        if result.state == CellState.SUCCESS:
            self.logger.append(
                "cell_completed",
                cell_id=cell_id,
                duration_seconds=result.duration_seconds,
                output_chars=len(result.output),
            )
            # Save useful variables after every successful agent cell.
            checkpoint = self.checkpoints.create(self.kernel, cell_id)
            result.checkpoint_sequence = checkpoint.sequence if checkpoint.ok else None
            if checkpoint.kernel_unresponsive:
                recovery = self._recover_kernel()
                result.recovery = recovery.state
                notice = recovery.notice or (
                    self.prompts.render(
                        "runtime/checkpoint_operation_recovery.template.txt",
                        checkpoint_sequence=recovery.sequence,
                    )
                )
                result.output = result.output.rstrip() + ("\n\n" if result.output.strip() else "") + notice
        elif result.state == CellState.PYTHON_ERROR:
            self.logger.append(
                "cell_python_error",
                cell_id=cell_id,
                duration_seconds=result.duration_seconds,
                error_name=result.error_name,
                error_value=result.error_value,
            )
        elif result.state in {CellState.TIMEOUT_INTERRUPTED, CellState.TIMEOUT_UNRESPONSIVE}:
            self.logger.append(
                "cell_timeout",
                cell_id=cell_id,
                state=result.state,
                duration_seconds=result.duration_seconds,
            )

        if result.state in {CellState.TIMEOUT_UNRESPONSIVE, CellState.KERNEL_DIED}:
            recovery = self._recover_kernel()
            result.recovery = recovery.state
            if recovery.notice:
                result.output = result.output.rstrip() + "\n\n" + recovery.notice
        return result

    def _recover_kernel(self) -> RestoreResult:
        self._recovery_cycles += 1
        if self._recovery_cycles > self.config.kernel.max_recovery_cycles:
            raise RuntimeError("kernel exceeded the configured hard recovery-cycle limit")
        if self.kernel:
            self.kernel.shutdown(force=True)
            self.kernel = None
        # Try recent checkpoints before continuing with an empty kernel.
        candidates = self.checkpoints.candidates()
        for attempt, manifest in enumerate(candidates, start=1):
            try:
                candidate_kernel = self._start_kernel()
            except Exception as exc:
                self.logger.append(
                    "kernel_restore_failed",
                    checkpoint_sequence=manifest.get("sequence"),
                    attempt=attempt,
                    error=f"recovery kernel failed to start: {type(exc).__name__}: {exc}",
                )
                continue
            self.logger.append("kernel_restarted", recovery_cycle=self._recovery_cycles, restore_attempt=attempt)
            restored = self.checkpoints.restore(candidate_kernel, manifest, attempt=attempt)
            if restored.state in {
                RecoveryState.CHECKPOINT_RESTORED,
                RecoveryState.CHECKPOINT_PARTIALLY_RESTORED,
            }:
                self.kernel = candidate_kernel
                return restored
            candidate_kernel.shutdown(force=True)
        self.kernel = self._start_kernel()
        self.logger.append(
            "kernel_fresh_start_after_restore_failure",
            recovery_cycle=self._recovery_cycles,
            attempted_checkpoints=[item.get("sequence") for item in candidates],
        )
        return RestoreResult(
            RecoveryState.CLEAN_KERNEL,
            notice=self.prompts.load("runtime/clean_kernel_restart.txt"),
        )

    def run(
        self,
        messages: list[dict[str, Any]],
        *,
        on_turn_boundary: TurnBoundaryHook | None = None,
        on_before_model_call: SystemPromptRefreshHook | None = None,
    ) -> AgentResult:
        if any(message.get("role") == "system" for message in messages):
            raise ValueError("RLMCore.run messages must not contain a system message; configure system.txt instead")
        self.start()
        system_message = {"role": "system", "content": self.system_prompt}
        history = [system_message, *(dict(message) for message in messages)]
        for message in history:
            self.logger.append("conversation_message", role=message.get("role"), content=message.get("content"))
        stop_reason = "unknown"
        error: str | None = None
        final_text: str | None = None
        answer: Any = None
        answer_valid = False
        turns = 0
        continuing_output = False
        continuation_attempts = 0
        output_fragments: list[str] = []
        try:
            while True:
                hard_limit = self.config.limits.hard_turn_limit
                if hard_limit and turns >= hard_limit:
                    stop_reason = "hard_turn_limit"
                    error = f"agent reached hard_turn_limit={hard_limit}"
                    self.logger.append("hard_turn_limit_reached", turn=turns, hard_turn_limit=hard_limit)
                    break
                # The model uses IPython; Python then calls approved host tools.
                tools = None if continuing_output else [self._ipython_schema]
                purpose = "output-continuation" if continuing_output else "agent"
                if continuing_output:
                    self.logger.append(
                        "model_output_continuation_started",
                        turn=turns + 1,
                        continuation_attempt=continuation_attempts + 1,
                    )
                self._apply_pre_model_refresh(on_before_model_call, history, turns)
                self.logger.append("turn_started", turn=turns + 1)
                response, history = self._request_with_compaction(
                    history, tools, purpose=purpose, turns=turns
                )
                turns += 1
                if continuing_output:
                    continuation_attempts += 1
                truncated_or_blocked = response.stop_reason in {"length", "content_filter"}
                assistant = self._assistant_message(
                    response,
                    include_tools=not truncated_or_blocked and not continuing_output,
                )
                # Only the newest assistant turn keeps its reasoning (some providers need it for the current tool
                # call). Providers bill and count resent reasoning as input, so older reasoning would fill the
                # context and force compactions. The full reasoning stays in the event log.
                for earlier in history:
                    if earlier.get("role") == "assistant":
                        earlier.pop("reasoning_content", None)
                        earlier.pop("thinking_blocks", None)
                history.append(assistant)
                self.logger.append(
                    "assistant",
                    turn=turns,
                    content=response.text,
                    reasoning_content=response.reasoning_content,
                    thinking_blocks=response.thinking_blocks,
                    tool_calls=[
                        {
                            "id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                        for call in response.tool_calls
                    ],
                    usage=response.usage,
                    cost=response.cost,
                    stop_reason=response.stop_reason,
                    raw_response=response.raw,
                )
                if response.stop_reason not in {"stop", "tool_calls", "length", "content_filter"}:
                    reason = "null" if response.stop_reason is None else str(response.stop_reason)
                    raise RuntimeError(
                        "MODEL_FINISH_REASON_UNSUPPORTED: "
                        + self.prompts.render(
                            "runtime/unsupported_finish_reason.template.txt",
                            finish_reason=reason,
                        )
                    )
                if response.stop_reason == "content_filter":
                    if response.text:
                        output_fragments.append(response.text)
                    self.logger.append(
                        "model_output_continuation_failed" if continuing_output else "model_output_blocked",
                        turn=turns,
                        reason="content_filter",
                    )
                    raise RuntimeError("MODEL_OUTPUT_BLOCKED: " + self.prompts.load("runtime/output_blocked.txt"))
                if continuing_output and response.tool_calls:
                    self.logger.append(
                        "model_output_continuation_failed",
                        turn=turns,
                        continuation_attempt=continuation_attempts,
                        reason="tool_call",
                        discarded_tool_calls=len(response.tool_calls),
                    )
                    raise RuntimeError(
                        "MODEL_OUTPUT_CONTINUATION_PROTOCOL_ERROR: "
                        + self.prompts.load("runtime/output_continuation_protocol_error.txt")
                    )
                if response.stop_reason == "length" and not continuing_output and not (response.text or "").strip():
                    # Reasoning used the whole output budget before any text or tool call. Asking to "continue the
                    # text" without tools would leave the model unable to act, so it gets its tools back with a
                    # request to take a smaller step. These retries count against output_continuation_attempts.
                    continuation_attempts += 1
                    # Drop the cut-off reasoning from the history: it is unusable and, kept, it would fill the
                    # context and force a compaction. It stays in the event log.
                    history[-1] = {"role": "assistant",
                                   "content": "(No output: the reasoning reached the output-token limit.)"}
                    self.logger.append(
                        "model_reasoning_truncated",
                        turn=turns,
                        continuation_attempt=continuation_attempts,
                        discarded_tool_calls=len(response.tool_calls),
                    )
                    self.logger.append("turn_completed", turn=turns, outcome="reasoning_truncated")
                    self._maybe_start_finalization(history, turns)
                    limit = self.config.limits.output_continuation_attempts
                    if limit == 0 or (limit > 0 and continuation_attempts >= limit):
                        self.logger.append(
                            "model_output_continuation_failed",
                            turn=turns,
                            continuation_attempts=continuation_attempts,
                            reason="limit",
                        )
                        raise RuntimeError(
                            "MODEL_OUTPUT_TRUNCATED: "
                            + self.prompts.render(
                                "runtime/output_truncated.template.txt",
                                attempts=continuation_attempts,
                            )
                        )
                    history.append({"role": "user", "content": self.prompts.load("runtime/reasoning_truncated.txt")})
                    continue
                if response.stop_reason == "length":
                    output_fragments.append(response.text)
                    self.logger.append(
                        "model_output_truncated",
                        turn=turns,
                        continuation_attempt=continuation_attempts,
                        fragment_chars=len(response.text),
                        discarded_tool_calls=len(response.tool_calls),
                    )
                    self.logger.append("turn_completed", turn=turns, outcome="output_truncated")
                    self._maybe_start_finalization(history, turns)
                    limit = self.config.limits.output_continuation_attempts
                    if limit == 0 or (limit > 0 and continuation_attempts >= limit):
                        self.logger.append(
                            "model_output_continuation_failed",
                            turn=turns,
                            continuation_attempts=continuation_attempts,
                            reason="limit",
                        )
                        raise RuntimeError(
                            "MODEL_OUTPUT_TRUNCATED: "
                            + self.prompts.render(
                                "runtime/output_truncated.template.txt",
                                attempts=continuation_attempts,
                            )
                        )
                    continuing_output = True
                    history.append({"role": "user", "content": self.prompts.load("runtime/output_continuation.txt")})
                    continue
                if continuing_output:
                    if response.stop_reason != "stop":
                        raise RuntimeError(
                            "MODEL_OUTPUT_CONTINUATION_PROTOCOL_ERROR: "
                            + self.prompts.load("runtime/output_continuation_protocol_error.txt")
                        )
                    output_fragments.append(response.text)
                    confirmation = "".join(output_fragments)
                    validation = self._validate_answer(history, turns)
                    if validation.ok:
                        final_text = confirmation
                        answer = validation.answer
                        answer_valid = True
                        stop_reason = "completed"
                        self.logger.append(
                            "model_output_continuation_completed",
                            turn=turns,
                            continuation_attempts=continuation_attempts,
                            assembled_chars=len(final_text),
                        )
                        self.logger.append("turn_completed", turn=turns, outcome="continued_final_answer")
                        break
                    continuing_output = False
                    continuation_attempts = 0
                    output_fragments.clear()
                    self.logger.append("turn_completed", turn=turns, outcome="answer_validation_failed")
                    self._maybe_start_finalization(history, turns)
                    continue
                if response.tool_calls:
                    continuation_attempts = 0  # a turn that acted ends any run of reasoning-only truncations
                    for call in response.tool_calls:
                        content = self._handle_model_tool_call(
                            call.name, call.arguments, call.id, current_turn=turns
                        )
                        tool_message = {"role": "tool", "tool_call_id": call.id, "content": content}
                        history.append(tool_message)
                        self.logger.append("tool_result", turn=turns, tool_call_id=call.id, content=content)
                    if self._apply_turn_boundary(on_turn_boundary, history, turns):
                        self.logger.append("turn_completed", turn=turns, outcome="turn_boundary_messages")
                        self._maybe_start_finalization(history, turns)
                        continue
                    if response.stop_reason == "stop":
                        validation = self._validate_answer(history, turns)
                        if validation.ok:
                            final_text = response.text
                            answer = validation.answer
                            answer_valid = True
                            stop_reason = "completed"
                            self.logger.append("turn_completed", turn=turns, outcome="tool_calls_and_valid_answer")
                            break
                        self.logger.append("turn_completed", turn=turns, outcome="answer_validation_failed")
                        self._maybe_start_finalization(history, turns)
                        continue
                    self.logger.append("turn_completed", turn=turns, outcome="tool_calls")
                    self._maybe_start_finalization(history, turns)
                    continue
                if response.stop_reason == "tool_calls":
                    raise RuntimeError(
                        "MODEL_FINISH_REASON_PROTOCOL_ERROR: "
                        "tool_calls finish reason contained no tool calls"
                    )
                if self._apply_turn_boundary(on_turn_boundary, history, turns):
                    self.logger.append("turn_completed", turn=turns, outcome="turn_boundary_messages")
                    self._maybe_start_finalization(history, turns)
                    continue
                # Text alone is not final; answer.json must pass its schema.
                validation = self._validate_answer(history, turns)
                if validation.ok:
                    final_text = response.text
                    answer = validation.answer
                    answer_valid = True
                    stop_reason = "completed"
                    self.logger.append("turn_completed", turn=turns, outcome="valid_answer")
                    break
                self.logger.append("turn_completed", turn=turns, outcome="answer_validation_failed")
                self._maybe_start_finalization(history, turns)
        except (ModelError, RuntimeError) as exc:
            stop_reason = "failed"
            error = f"{type(exc).__name__}: {exc}"
            self.logger.append("agent_failed", turn=turns, error=error)
        except KeyboardInterrupt:
            interrupted_at = datetime.now(UTC).isoformat()
            self.logger.append(
                "agent.completed",
                status="interrupted",
                turns=turns,
                stop_reason="interrupted",
                answer_path=None,
                error="execution interrupted by user",
            )
            self._update_agent_state(
                status="interrupted",
                finished_at=interrupted_at,
                turns=turns,
                stop_reason="interrupted",
                error="execution interrupted by user",
            )
            raise
        except Exception as exc:
            unexpected_error = f"{type(exc).__name__}: {exc}"
            self.logger.append(
                "agent.completed",
                status="failed",
                turns=turns,
                stop_reason="unexpected_error",
                answer_path=None,
                error=unexpected_error,
            )
            self._update_agent_state(
                status="failed",
                finished_at=datetime.now(UTC).isoformat(),
                turns=turns,
                stop_reason="unexpected_error",
                error=unexpected_error,
            )
            raise
        ok = answer_valid and error is None
        canonical_answer_path: Path | None = None
        if self._canonical_artifacts and ok:
            canonical_answer_path = self.artifact_dir / "answer.json"
            _write_json(canonical_answer_path, answer)
        self.logger.append(
            "agent.completed",
            status="completed" if ok else "failed",
            turns=turns,
            stop_reason=stop_reason,
            answer_path=str(canonical_answer_path) if canonical_answer_path is not None else None,
            answer_valid=answer_valid,
            error=error,
        )
        events = self.logger.read_all()
        report = build_execution_stats(
            events,
            stop_reason=stop_reason,
            turns=turns,
            limits=self.config.limits,
            cost_budget=self.cost_budget.snapshot(),
            answer_contract={
                "schema_path": str(self.answer_contract.schema_path),
                "schema_sha256": self.answer_contract.schema_sha256,
                "answer_path": str(self.answer_contract.answer_path),
            },
        )
        if self._canonical_artifacts:
            self._update_agent_state(
                status="completed" if ok else "failed",
                finished_at=datetime.now(UTC).isoformat(),
                turns=turns,
                usage=report.get("model_usage", {}),
                cost=report.get("model_cost"),
                stop_reason=stop_reason,
                answer_path=str(canonical_answer_path) if canonical_answer_path is not None else None,
                answer_valid=answer_valid,
                error=error,
            )
        else:
            _write_json(self.artifact_dir / "report.json", report)
        text_artifact_root = (
            self.artifact_dir / "artifacts"
            if self._canonical_artifacts
            else self.artifact_dir
        )
        if final_text is not None:
            text_artifact_root.mkdir(parents=True, exist_ok=True)
            (text_artifact_root / "final.txt").write_text(final_text + "\n", encoding="utf-8")
        elif output_fragments:
            text_artifact_root.mkdir(parents=True, exist_ok=True)
            (text_artifact_root / "partial_output.txt").write_text(
                "".join(output_fragments),
                encoding="utf-8",
            )
        return AgentResult(
            ok=ok,
            final_text=final_text,
            turns=turns,
            messages=history,
            stop_reason=stop_reason,
            error=error,
            report=report,
            answer=answer,
            answer_path=(
                str(canonical_answer_path or self.answer_contract.answer_path)
                if answer_valid
                else None
            ),
        )

    def _apply_pre_model_refresh(
        self,
        hook: SystemPromptRefreshHook | None,
        history: list[dict[str, Any]],
        completed_turns: int,
    ) -> None:
        if hook is None:
            return
        boundary = TurnBoundary(
            run_id=self.config.run_id,
            agent_id=self.config.agent_id,
            role=self.config.role,
            turn=completed_turns,
        )
        try:
            replacement = hook(boundary)
        except Exception as exc:
            raise RuntimeError(
                f"SYSTEM_PROMPT_REFRESH_HOOK_FAILED: {type(exc).__name__}: {exc}"
            ) from exc
        if replacement is None:
            return
        if not isinstance(replacement, str) or not replacement.strip():
            raise RuntimeError(
                "SYSTEM_PROMPT_REFRESH_HOOK_INVALID: expected non-empty text or None"
            )
        if replacement == self.system_prompt:
            return
        self.system_prompt = replacement
        history[0] = {"role": "system", "content": replacement}
        self.logger.append(
            "system_prompt_replaced",
            turn=completed_turns,
            source="before_model_call",
            content=replacement,
            prompt_sha256=hashlib.sha256(replacement.encode("utf-8")).hexdigest(),
        )

    def _apply_turn_boundary(
        self,
        hook: TurnBoundaryHook | None,
        history: list[dict[str, Any]],
        turn: int,
    ) -> bool:
        if hook is None:
            return False
        boundary = TurnBoundary(
            run_id=self.config.run_id,
            agent_id=self.config.agent_id,
            role=self.config.role,
            turn=turn,
        )
        self.logger.append("turn_boundary_started", turn=turn)
        try:
            action = hook(boundary)
        except Exception as exc:
            raise RuntimeError(
                f"TURN_BOUNDARY_HOOK_FAILED: {type(exc).__name__}: {exc}"
            ) from exc
        if isinstance(action, TurnBoundaryAction):
            messages = list(action.messages)
            replacement = action.replacement_system_prompt
        elif isinstance(action, list):
            messages = action
            replacement = None
        else:
            raise RuntimeError(
                "TURN_BOUNDARY_HOOK_INVALID: expected TurnBoundaryAction or a list of user messages"
            )
        if replacement is not None:
            if not isinstance(replacement, str) or not replacement.strip():
                raise RuntimeError(
                    "TURN_BOUNDARY_HOOK_INVALID: replacement_system_prompt must be non-empty text"
                )
            if replacement != self.system_prompt:
                self.system_prompt = replacement
                history[0] = {"role": "system", "content": replacement}
                self.logger.append(
                    "system_prompt_replaced",
                    turn=turn,
                    content=replacement,
                    prompt_sha256=hashlib.sha256(replacement.encode("utf-8")).hexdigest(),
                )
        normalized: list[dict[str, str]] = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise RuntimeError(
                    f"TURN_BOUNDARY_HOOK_INVALID: message {index} must be an object"
                )
            if set(message) != {"role", "content"} or message.get("role") != "user":
                raise RuntimeError(
                    f"TURN_BOUNDARY_HOOK_INVALID: message {index} must contain only role='user' and content"
                )
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError(
                    f"TURN_BOUNDARY_HOOK_INVALID: message {index} content must be non-empty text"
                )
            normalized.append({"role": "user", "content": content})
        history.extend(normalized)
        self.logger.append(
            "turn_boundary_completed",
            turn=turn,
            injected_messages=len(normalized),
            system_prompt_replaced=replacement is not None,
        )
        for message in normalized:
            self.logger.append(
                "conversation_message",
                role="user",
                content=message["content"],
                source="turn_boundary",
            )
        return bool(normalized)

    def _validate_answer(
        self, history: list[dict[str, Any]], turn: int
    ) -> AnswerValidationResult:
        self.logger.append(
            "answer_validation_started",
            turn=turn,
            answer_path=str(self.answer_contract.answer_path),
            schema_sha256=self.answer_contract.schema_sha256,
        )
        result = self.answer_contract.validate()
        if result.ok:
            self.logger.append(
                "answer_validation_completed",
                turn=turn,
                answer_path=str(self.answer_contract.answer_path),
                schema_sha256=self.answer_contract.schema_sha256,
            )
            return result
        self.logger.append(
            "answer_validation_failed",
            turn=turn,
            answer_path=str(self.answer_contract.answer_path),
            errors=result.errors,
        )
        feedback = self.prompts.render(
            "runtime/answer_validation_failed.template.txt",
            answer_path=str(self.answer_contract.answer_path),
            validation_errors=json.dumps(result.errors, ensure_ascii=False, sort_keys=True, indent=2),
        )
        history.append({"role": "user", "content": feedback})
        # Let the same agent repair its file on the next turn.
        self.logger.append("answer_validation_feedback", turn=turn, errors=result.errors)
        return result

    def _request_with_compaction(
        self,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        purpose: str,
        turns: int,
    ) -> tuple[Any, list[dict[str, Any]]]:
        force = False
        trigger = "calculator"
        while True:
            # Shrink history before the provider rejects an oversized request.
            if force or self.compactor.needs_compaction(history, tools):
                history = self._compact_until_fit(history, tools, trigger=trigger, force=force)
            if self._maybe_start_finalization(history, turns):
                force = False
                trigger = "calculator"
                continue
            try:
                request_options: dict[str, Any] = {
                    "purpose": purpose,
                    "max_output_tokens": self.config.model.max_output_tokens,
                }
                if isinstance(self.model, ModelClient):
                    request_options["turn"] = turns + 1
                response = self.model.complete(history, tools, **request_options)
            except ModelContextOverflow:
                self._ensure_compaction_episode("provider_context_overflow")
                self.logger.append(
                    "provider_context_overflow",
                    purpose=purpose,
                    episode_id=self._compaction_episode_id,
                    estimated_tokens=self.compactor.estimate_request(history, tools),
                )
                trigger = "provider_context_overflow"
                force = True
                continue
            self.cost_budget.record(response, purpose=purpose)
            self._reset_compaction_episode()
            return response, history

    def _compact_until_fit(
        self,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        trigger: str,
        force: bool,
    ) -> list[dict[str, Any]]:
        assert self.kernel is not None
        if self.config.compaction.total_compaction_attempts == 0:
            self._raise_compaction_failure("COMPACTION_DISABLED", "runtime/compaction_disabled.txt")
        self._ensure_compaction_episode(trigger)
        while force or self.compactor.needs_compaction(history, tools):
            recursive = self._compaction_episode_passes > 0
            if recursive:
                next_recursive = self._compaction_recursive_passes + 1
                limit = self.config.compaction.compaction_recursive_attempts
                if limit == 0 or (limit > 0 and next_recursive > limit):
                    self.logger.append(
                        "compaction_limit_reached",
                        episode_id=self._compaction_episode_id,
                        category="recursive",
                        recursive_passes=self._compaction_recursive_passes,
                    )
                    self._raise_compaction_failure(
                        "COMPACTION_RECURSIVE_LIMIT_REACHED",
                        "runtime/compaction_recursive_limit.template.txt",
                        recursive_attempts=self._compaction_recursive_passes,
                    )
                self._compaction_recursive_passes = next_recursive
                self.logger.append(
                    "compaction_recursive_requested",
                    episode_id=self._compaction_episode_id,
                    trigger=trigger,
                    recursive_pass=self._compaction_recursive_passes,
                )
            total_pass = self.compactor.reserve_pass()
            if total_pass is None:
                limit = self.config.compaction.total_compaction_attempts
                category = "COMPACTION_DISABLED" if limit == 0 else "TOTAL_COMPACTION_LIMIT_REACHED"
                prompt = (
                    "runtime/compaction_disabled.txt"
                    if limit == 0
                    else "runtime/compaction_total_limit.template.txt"
                )
                variables = {} if limit == 0 else {"total_attempts": limit}
                self.logger.append(
                    "compaction_limit_reached",
                    episode_id=self._compaction_episode_id,
                    category="total",
                    total_passes=self.compactor.total_passes,
                )
                self._raise_compaction_failure(category, prompt, **variables)
            self._compaction_episode_passes += 1
            pass_number = self._compaction_episode_passes
            keep_tokens = self.config.compaction.keep_recent_tokens // (2 ** self._compaction_recursive_passes)
            pre_tokens = self.compactor.estimate_request(history, tools)
            self.logger.append(
                "compaction_pass_started",
                episode_id=self._compaction_episode_id,
                trigger=trigger,
                pass_number=pass_number,
                recursive_passes=self._compaction_recursive_passes,
                total_passes=total_pass,
                pre_tokens=pre_tokens,
                keep_tokens=keep_tokens,
            )
            inventory = self.kernel.namespace_inventory() if self.kernel.alive else {}
            try:
                result = self.compactor.compact_pass(
                    history,
                    inventory,
                    checkpoint_manifest=self.checkpoints.latest_manifest(),
                    trigger=trigger,
                    episode_id=self._compaction_episode_id,
                    pass_number=pass_number,
                    recursive_passes=self._compaction_recursive_passes,
                    total_passes=total_pass,
                    request_tools=tools,
                    max_output_tokens=self.config.model.max_output_tokens,
                    keep_tokens=keep_tokens,
                )
            except Exception as exc:
                self.logger.append(
                    "compaction_pass_failed",
                    episode_id=self._compaction_episode_id,
                    trigger=trigger,
                    pass_number=pass_number,
                    failure_category="COMPACTION_INTERNAL_ERROR",
                    error=f"{type(exc).__name__}: {exc}",
                )
                self._raise_compaction_failure(
                    "COMPACTION_INTERNAL_ERROR",
                    "runtime/compaction_internal_error.template.txt",
                    error=f"{type(exc).__name__}: {exc}",
                )
            if result.state == CompactionState.FAILED:
                self.logger.append(
                    "compaction_pass_failed",
                    episode_id=self._compaction_episode_id,
                    trigger=trigger,
                    pass_number=pass_number,
                    failure_category=result.failure_category,
                    error=result.error,
                )
                category = result.failure_category or "COMPACTION_INTERNAL_ERROR"
                if category == "COMPACTION_INPUT_UNFIT":
                    self._raise_compaction_failure(category, "runtime/compaction_input_unfit.txt")
                self._raise_compaction_failure(
                    "COMPACTION_INTERNAL_ERROR",
                    "runtime/compaction_internal_error.template.txt",
                    error=result.error or "unknown error",
                )
            history = result.messages
            force = False
            fits = self.compactor.request_fits(history, tools)
            self.logger.append(
                "compaction_pass_completed",
                episode_id=self._compaction_episode_id,
                trigger=trigger,
                pass_number=pass_number,
                recursive_passes=self._compaction_recursive_passes,
                total_passes=total_pass,
                pre_tokens=result.pre_tokens,
                post_tokens=result.post_tokens,
                fits=fits,
                degraded=result.degraded,
                summary_attempts=result.summary_attempts,
                summary_failures=result.summary_failures,
            )
            if fits:
                return history
            reduction = result.pre_tokens - result.post_tokens
            required = max(1_000, math.ceil(result.pre_tokens * 0.05))
            if reduction < required:
                self.logger.append(
                    "compaction_pass_failed",
                    episode_id=self._compaction_episode_id,
                    trigger=trigger,
                    pass_number=pass_number,
                    failure_category="COMPACTION_NO_PROGRESS",
                    pre_tokens=result.pre_tokens,
                    post_tokens=result.post_tokens,
                    required_reduction=required,
                )
                self._raise_compaction_failure(
                    "COMPACTION_NO_PROGRESS",
                    "runtime/compaction_no_progress.template.txt",
                    pre_tokens=result.pre_tokens,
                    post_tokens=result.post_tokens,
                )
        return history

    def _reset_compaction_episode(self) -> None:
        self._compaction_episode_id = None
        self._compaction_episode_passes = 0
        self._compaction_recursive_passes = 0

    def _ensure_compaction_episode(self, trigger: str) -> None:
        if self._compaction_episode_id is not None:
            return
        self._compaction_episode_id = f"compact-{uuid.uuid4().hex[:12]}"
        self._compaction_episode_passes = 0
        self._compaction_recursive_passes = 0
        self.logger.append(
            "compaction_episode_started",
            episode_id=self._compaction_episode_id,
            trigger=trigger,
        )

    def _raise_compaction_failure(self, category: str, prompt: str, **variables: Any) -> None:
        message = self.prompts.render(prompt, **variables) if variables else self.prompts.load(prompt)
        raise RuntimeError(f"{category}: {message}")

    @staticmethod
    def _assistant_message(response: Any, *, include_tools: bool = True) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": response.text or None}
        if response.reasoning_content is not None:
            message["reasoning_content"] = response.reasoning_content
        if response.thinking_blocks is not None:
            message["thinking_blocks"] = response.thinking_blocks
        if include_tools and response.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in response.tool_calls
            ]
        return message

    def _handle_model_tool_call(
        self,
        name: str,
        arguments: dict[str, Any],
        call_id: str,
        *,
        current_turn: int,
    ) -> str:
        self.logger.append(
            "tool.call",
            _spill_large=True,
            layer="model",
            turn=current_turn,
            tool_call_id=call_id,
            tool=name,
            arguments=arguments,
        )
        state = "rejected"
        if name != "ipython":
            content = self.prompts.render("runtime/unknown_provider_tool.template.txt", tool_name=name)
        elif "_malformed" in arguments or not isinstance(arguments.get("code"), str):
            content = self.prompts.load("runtime/invalid_ipython_arguments.txt")
        else:
            code = arguments["code"]
            cell_id = f"{call_id}-{uuid.uuid4().hex[:8]}"
            self.logger.append(
                "python.execute",
                _spill_large=True,
                turn=current_turn,
                tool_call_id=call_id,
                cell_id=cell_id,
                code=code,
            )
            result = self.execute_cell(code, cell_id=cell_id)
            state = result.state
            event_output = result.full_output if result.full_output is not None else result.output
            if result.state == CellState.SUCCESS:
                self.logger.append(
                    "python.stdout",
                    _spill_large=True,
                    turn=current_turn,
                    tool_call_id=call_id,
                    cell_id=cell_id,
                    content=event_output,
                    duration_seconds=result.duration_seconds,
                    execution_count=result.execution_count,
                )
            else:
                self.logger.append(
                    "python.stderr",
                    _spill_large=True,
                    turn=current_turn,
                    tool_call_id=call_id,
                    cell_id=cell_id,
                    content=event_output,
                    state=result.state,
                    error_name=result.error_name,
                    error_value=result.error_value,
                    duration_seconds=result.duration_seconds,
                )
            content = result.output or self.prompts.load("runtime/empty_cell_result.txt")
        returned = self._with_budget_suffix(content, current_turn)
        self.logger.append(
            "tool.result",
            _spill_large=True,
            layer="model",
            turn=current_turn,
            tool_call_id=call_id,
            tool=name,
            state=state,
            result=returned,
        )
        return returned

    def _with_budget_suffix(self, content: str, current_turn: int) -> str:
        soft = self.config.limits.soft_turn_limit
        hard = self.config.limits.hard_turn_limit
        suffix = self.prompts.render(
            "runtime/budget.template.txt",
            current_turn=current_turn,
            turn_target=f"/{soft}" if soft else "",
            cost_segment=self.cost_budget.suffix_segment(),
        )
        self.logger.append(
            "budget_suffix_rendered",
            turn=current_turn,
            cost_budget=self.cost_budget.snapshot(),
            soft_turn_limit=soft or None,
            hard_turn_limit=hard or None,
            turns_remaining=max(0, hard - current_turn) if hard else None,
        )
        if self.cost_budget.unpriced_calls:
            warning = self.prompts.render(
                "runtime/cost_unavailable.template.txt",
                unpriced_calls=self.cost_budget.unpriced_calls,
            )
            suffix += "\n" + warning
        return content.rstrip() + "\n\n" + suffix

    def _maybe_start_finalization(self, history: list[dict[str, Any]], turns: int) -> bool:
        soft = self.config.limits.soft_turn_limit
        reasons = []
        if soft and turns >= soft:
            reasons.append("turn")
        if self.cost_budget.reached:
            reasons.append("cost")
        if self._finalization_started or not reasons:
            return False
        self._finalization_started = True
        self.broker.disable_tools(reason="soft_" + "_and_".join(reasons) + "_limit")
        message = self.prompts.load("runtime/soft_turn_finalization.txt")
        history.append({"role": "user", "content": message})
        if "turn" in reasons:
            self.logger.append("soft_turn_limit_reached", turn=turns, soft_turn_limit=soft)
        self.logger.append(
            "soft_finalization_started",
            turn=turns,
            reasons=reasons,
            used_usd=self.cost_budget.snapshot()["used_usd"],
            soft_cost_limit_usd=self.cost_budget.snapshot()["limit_usd"],
        )
        return True


def _safe(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "-", value).strip(".-")
    return cleaned or "unknown"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
