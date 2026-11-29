"""Deterministic request sizing and cumulative conversation compaction."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
from itertools import count
import json
import math
import re
from typing import Any

from .config import CompactionConfig, ModelConfig
from .cost_budget import AgentCostBudget
from .events import EventLogger
from .model import ModelClient
from .prompts import PromptStore


class CompactionState(StrEnum):
    NOT_NEEDED = "not_needed"
    COMPLETED = "completed"
    DEGRADED_FALLBACK = "degraded_fallback"
    FAILED = "failed"


@dataclass(slots=True)
class CompactionResult:
    state: CompactionState
    messages: list[dict[str, Any]]
    summary: str | None = None
    pre_tokens: int = 0
    post_tokens: int = 0
    error: str | None = None
    trigger: str | None = None
    episode_id: str | None = None
    pass_number: int = 0
    recursive_passes: int = 0
    total_passes: int = 0
    summary_attempts: int = 0
    summary_failures: int = 0
    degraded: bool = False
    failure_category: str | None = None


REQUIRED_HEADINGS = (
    "## Goal",
    "## Constraints and Contracts",
    "## Progress and Findings",
    "## Key Decisions",
    "## Failures and Dead Ends",
    "## Kernel State and Checkpoints",
    "## Files and Artifacts",
    "## Next Steps",
    "## Critical Exact Values",
)

_SUMMARY_RE = re.compile(
    r'^<conversation_summary source_sha256="[^"]+">\n(?P<summary>.*)\n</conversation_summary>$',
    re.DOTALL,
)


class ConversationCompactor:
    def __init__(
        self,
        config: CompactionConfig,
        model_config: ModelConfig,
        model: ModelClient,
        logger: EventLogger,
        prompts: PromptStore,
        cost_budget: AgentCostBudget | None = None,
    ) -> None:
        self.config = config
        self.model_config = model_config
        self.model = model
        self.logger = logger
        self.prompts = prompts
        self.cost_budget = cost_budget
        self.previous_summary: str | None = None
        self.total_passes = 0

    @property
    def safe_request_tokens(self) -> int:
        # Reserve space for the model's answer and provider overhead.
        return self.model_config.context_window - self.model_config.reserve_tokens

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        try:
            from litellm import token_counter

            estimated = int(token_counter(model=self.model_config.provider_model, messages=messages))
            if any(
                message.get("reasoning_content") is not None
                or message.get("thinking_blocks") is not None
                for message in messages
            ):
                encoded = json.dumps(messages, ensure_ascii=False, default=str)
                estimated = max(estimated, math.ceil(len(encoded) / 4) + 4 * len(messages))
            return estimated
        except Exception:
            encoded = json.dumps(messages, ensure_ascii=False, default=str)
            return max(1, math.ceil(len(encoded) / 4) + 4 * len(messages))

    def estimate_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_output_tokens: int | None = None,
    ) -> int:
        tool_text = json.dumps(tools or [], ensure_ascii=False, sort_keys=True, default=str)
        tool_tokens = math.ceil(len(tool_text) / 3)
        output_tokens = self.model_config.max_output_tokens if max_output_tokens is None else max_output_tokens
        protocol_tokens = 256 + 8 * len(messages) + 16 * len(tools or [])
        return self.estimate_tokens(messages) + tool_tokens + int(output_tokens or 0) + protocol_tokens

    def request_fits(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_output_tokens: int | None = None,
    ) -> bool:
        return self.estimate_request(messages, tools, max_output_tokens) <= self.safe_request_tokens

    def needs_compaction(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_output_tokens: int | None = None,
    ) -> bool:
        return not self.request_fits(messages, tools, max_output_tokens)

    def reserve_pass(self) -> int | None:
        limit = self.config.total_compaction_attempts
        if limit == 0 or (limit > 0 and self.total_passes >= limit):
            return None
        self.total_passes += 1
        return self.total_passes

    def compact(
        self,
        messages: list[dict[str, Any]],
        kernel_state: dict[str, str],
        *,
        checkpoint_manifest: dict[str, Any] | None = None,
        emergency: bool = False,
    ) -> CompactionResult:
        """Run one direct compaction pass; the core owns recursive coordination."""
        total_pass = self.reserve_pass()
        if total_pass is None:
            return CompactionResult(
                CompactionState.FAILED,
                messages,
                error="compaction is disabled or its total limit is exhausted",
                failure_category="COMPACTION_DISABLED",
            )
        return self.compact_pass(
            messages,
            kernel_state,
            checkpoint_manifest=checkpoint_manifest,
            trigger="provider_context_overflow" if emergency else "calculator",
            episode_id="direct",
            pass_number=1,
            recursive_passes=0,
            total_passes=total_pass,
            request_tools=None,
            max_output_tokens=self.model_config.max_output_tokens,
            keep_tokens=self.config.keep_recent_tokens,
        )

    def compact_pass(
        self,
        messages: list[dict[str, Any]],
        kernel_state: dict[str, str],
        *,
        checkpoint_manifest: dict[str, Any] | None,
        trigger: str,
        episode_id: str,
        pass_number: int,
        recursive_passes: int,
        total_passes: int,
        request_tools: list[dict[str, Any]] | None,
        max_output_tokens: int | None,
        keep_tokens: int,
    ) -> CompactionResult:
        pre_tokens = self.estimate_request(messages, request_tools, max_output_tokens)
        # Keep recent turns and summarize the older part.
        visible = self._preview_oversized_tools(messages)
        split = self._split(visible, keep_tokens)
        if split is None:
            return CompactionResult(
                CompactionState.FAILED,
                visible,
                pre_tokens=pre_tokens,
                post_tokens=pre_tokens,
                error="no eligible history remains",
                trigger=trigger,
                episode_id=episode_id,
                pass_number=pass_number,
                recursive_passes=recursive_passes,
                total_passes=total_passes,
                failure_category="COMPACTION_INPUT_UNFIT",
            )
        prefix, previous_summary, evicted_units, retained = split
        cumulative = previous_summary or self.previous_summary
        summary_attempts = 0
        summary_failures = 0
        degraded = False
        pending = list(evicted_units) or [[]]

        while pending:
            chunk, consumed = self._next_chunk(
                pending,
                prefix,
                cumulative,
                kernel_state,
                checkpoint_manifest,
            )
            if consumed == 0:
                return CompactionResult(
                    CompactionState.FAILED,
                    visible,
                    pre_tokens=pre_tokens,
                    post_tokens=pre_tokens,
                    error="a summarizer input chunk cannot fit safely",
                    trigger=trigger,
                    episode_id=episode_id,
                    pass_number=pass_number,
                    recursive_passes=recursive_passes,
                    total_passes=total_passes,
                    summary_attempts=summary_attempts,
                    summary_failures=summary_failures,
                    failure_category="COMPACTION_INPUT_UNFIT",
                )
            source_messages = [item for unit in chunk for item in unit]
            source = self._source_text(source_messages)
            source_hash = hashlib.sha256(source.encode()).hexdigest()
            summary, attempts, failures = self._generate_summary(
                prefix,
                source,
                cumulative,
                kernel_state,
                checkpoint_manifest,
            )
            summary_attempts += attempts
            summary_failures += failures
            if summary is None:
                summary = self._degraded_summary(
                    cumulative,
                    kernel_state,
                    checkpoint_manifest,
                    len(source_messages),
                    source_hash,
                )
                degraded = True
            cumulative = summary
            pending = pending[consumed:]

        assert cumulative is not None
        self.previous_summary = cumulative
        source_hash = hashlib.sha256(
            self._source_text([item for unit in evicted_units for item in unit]).encode()
        ).hexdigest()
        synthetic = {
            "role": "user",
            "content": self.prompts.render(
                "compaction/wrapper.template.txt",
                source_sha256=source_hash,
                summary=cumulative,
            ),
        }
        compacted = prefix + [synthetic] + retained
        post_tokens = self.estimate_request(compacted, request_tools, max_output_tokens)
        state = CompactionState.DEGRADED_FALLBACK if degraded else CompactionState.COMPLETED
        self.logger.append(
            "conversation_compacted",
            state=state,
            trigger=trigger,
            episode_id=episode_id,
            pass_number=pass_number,
            recursive_passes=recursive_passes,
            total_passes=total_passes,
            summary_attempts=summary_attempts,
            summary_failures=summary_failures,
            degraded=degraded,
            pre_tokens=pre_tokens,
            post_tokens=post_tokens,
            evicted_messages=sum(len(unit) for unit in evicted_units),
            retained_messages=len(retained),
            source_sha256=source_hash,
            summary_sha256=hashlib.sha256(cumulative.encode()).hexdigest(),
        )
        return CompactionResult(
            state,
            compacted,
            cumulative,
            pre_tokens,
            post_tokens,
            trigger=trigger,
            episode_id=episode_id,
            pass_number=pass_number,
            recursive_passes=recursive_passes,
            total_passes=total_passes,
            summary_attempts=summary_attempts,
            summary_failures=summary_failures,
            degraded=degraded,
        )

    def _split(
        self,
        messages: list[dict[str, Any]],
        keep_tokens: int,
    ) -> tuple[list[dict[str, Any]], str | None, list[list[dict[str, Any]]], list[dict[str, Any]]] | None:
        if len(messages) < 3:
            return None
        system_index = next((index for index, item in enumerate(messages) if item.get("role") == "system"), None)
        anchor_index = next((index for index, item in enumerate(messages) if item.get("role") == "user"), None)
        fixed_indices = {index for index in (system_index, anchor_index) if index is not None}
        boundary = max(fixed_indices, default=-1) + 1
        prefix = [item for index, item in enumerate(messages[:boundary]) if index in fixed_indices]
        previous_summary: str | None = None
        remainder: list[dict[str, Any]] = []
        for message in messages[boundary:]:
            match = _SUMMARY_RE.match(str(message.get("content") or "")) if message.get("role") == "user" else None
            if match and previous_summary is None:
                previous_summary = match.group("summary")
            else:
                remainder.append(message)
        units = self._atomic_units(remainder)
        retained_units: list[list[dict[str, Any]]] = []
        used = 0
        for unit in reversed(units):
            size = self.estimate_tokens(unit)
            if used + size > keep_tokens:
                break
            retained_units.append(unit)
            used += size
        retained_units.reverse()
        evicted_count = len(units) - len(retained_units)
        if evicted_count <= 0 and previous_summary is None:
            return None
        evicted = units[:evicted_count]
        retained = [item for unit in retained_units for item in unit]
        return prefix, previous_summary, evicted, retained

    @staticmethod
    def _atomic_units(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        # Never separate a tool result from the call that requested it.
        units: list[list[dict[str, Any]]] = []
        index = 0
        while index < len(messages):
            unit = [messages[index]]
            if messages[index].get("role") == "assistant":
                index += 1
                while index < len(messages) and messages[index].get("role") == "tool":
                    unit.append(messages[index])
                    index += 1
                units.append(unit)
                continue
            units.append(unit)
            index += 1
        return units

    def _next_chunk(
        self,
        units: list[list[dict[str, Any]]],
        prefix: list[dict[str, Any]],
        previous_summary: str | None,
        kernel_state: dict[str, str],
        checkpoint: dict[str, Any] | None,
    ) -> tuple[list[list[dict[str, Any]]], int]:
        selected: list[list[dict[str, Any]]] = []
        for unit in units:
            candidate = selected + [unit]
            source = self._source_text([item for value in candidate for item in value])
            request = self._summary_request(
                prefix,
                source,
                previous_summary,
                kernel_state,
                checkpoint,
                "",
            )
            if self.request_fits(request, None, self.config.summary_max_tokens):
                selected = candidate
            else:
                break
        return selected, len(selected)

    def _generate_summary(
        self,
        prefix: list[dict[str, Any]],
        source: str,
        previous_summary: str | None,
        kernel_state: dict[str, str],
        checkpoint: dict[str, Any] | None,
    ) -> tuple[str | None, int, int]:
        limit = self.config.compaction_summary_attempts
        if limit == 0:
            return None, 0, 0
        attempts = count(1) if limit == -1 else range(1, limit + 1)
        validation_error = ""
        used = 0
        failures = 0
        # Invalid summaries receive feedback and can be retried.
        for attempt in attempts:
            if self.cost_budget is not None and self.cost_budget.reached:
                break
            used = attempt
            request = self._summary_request(
                prefix,
                source,
                previous_summary,
                kernel_state,
                checkpoint,
                validation_error,
            )
            if not self.request_fits(request, None, self.config.summary_max_tokens):
                return None, used - 1, failures
            try:
                response = self.model.complete(
                    request,
                    tools=None,
                    purpose="compaction",
                    max_output_tokens=self.config.summary_max_tokens,
                )
                if self.cost_budget is not None:
                    self.cost_budget.record(response, purpose="compaction")
                summary = response.text.strip()
                validation_error = self._validate(summary, response.tool_calls, response.stop_reason)
                if not validation_error:
                    return summary, used, failures
            except Exception as exc:
                validation_error = f"{type(exc).__name__}: {exc}"
            failures += 1
            self.logger.append(
                "compaction_summary_attempt_failed",
                attempt=used,
                error=validation_error,
            )
            if self.cost_budget is not None and self.cost_budget.reached:
                break
        return None, used, failures

    def _summary_request(
        self,
        prefix: list[dict[str, Any]],
        source: str,
        previous_summary: str | None,
        kernel_state: dict[str, str],
        checkpoint: dict[str, Any] | None,
        validation_error: str,
    ) -> list[dict[str, Any]]:
        prompt = self.prompts.render(
            "compaction/system.template.txt",
            required_headings="\n".join(REQUIRED_HEADINGS),
            previous_summary=previous_summary or "(none)",
            kernel_state=json.dumps(kernel_state, sort_keys=True),
            checkpoint_manifest=json.dumps(checkpoint or {}, sort_keys=True, default=str),
            source=source,
            validation_feedback=validation_error or "(none)",
        )
        return list(prefix) + [{"role": "user", "content": prompt}]

    def _validate(self, summary: str, tool_calls: list[Any], stop_reason: str | None = None) -> str:
        if stop_reason in {"length", "content_filter"}:
            return f"compaction response ended with {stop_reason}"
        if tool_calls:
            return "compaction response must not contain tool calls"
        if not summary:
            return "compaction response is empty"
        missing = [heading for heading in REQUIRED_HEADINGS if heading not in summary]
        if missing:
            return "missing headings: " + ", ".join(missing)
        if self.estimate_tokens([{"role": "user", "content": summary}]) > self.config.summary_max_tokens:
            return "summary exceeds summary_max_tokens"
        return ""

    def _source_text(self, messages: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"<message index={index}>\n{json.dumps(self._without_reasoning(message), ensure_ascii=False, default=str)}\n</message>"
            for index, message in enumerate(messages)
        ) or "(no newly evicted messages; compress the previous summary)"

    @staticmethod
    def _without_reasoning(message: dict[str, Any]) -> dict[str, Any]:
        visible = dict(message)
        visible.pop("reasoning_content", None)
        visible.pop("thinking_blocks", None)
        return visible

    def _preview_oversized_tools(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        cap = self.config.tool_result_preview_chars
        for message in messages:
            copied = dict(message)
            content = copied.get("content")
            if copied.get("role") == "tool" and isinstance(content, str) and len(content) > cap:
                digest = hashlib.sha256(content.encode()).hexdigest()
                marker = (
                    f"[tool result preview; original_chars={len(content)}; sha256={digest}; "
                    f"tool_call_id={copied.get('tool_call_id')}; full_value=events.jsonl]\n"
                )
                remaining = max(0, cap - len(marker))
                head = remaining // 2
                tail = remaining - head
                copied["content"] = marker + content[:head] + (content[-tail:] if tail else "")
                self.logger.append(
                    "compaction_tool_result_previewed",
                    tool_call_id=copied.get("tool_call_id"),
                    original_chars=len(content),
                    preview_chars=len(copied["content"]),
                    content_sha256=digest,
                )
            output.append(copied)
        return output

    def _degraded_summary(
        self,
        previous_summary: str | None,
        kernel_state: dict[str, str],
        checkpoint: dict[str, Any] | None,
        evicted_count: int,
        source_hash: str,
    ) -> str:
        values = {
            "evicted_messages": evicted_count,
            "source_sha256": source_hash,
            "checkpoint_sequence": (checkpoint or {}).get("sequence"),
        }
        return self.prompts.render(
            "compaction/degraded.template.txt",
            previous_summary=previous_summary or "LLM summary generation failed; consult durable events.",
            kernel_and_checkpoint=json.dumps(
                {"variables": kernel_state, "checkpoint": checkpoint or {}}, sort_keys=True, default=str
            ),
            critical_values=json.dumps(values, sort_keys=True),
        )
