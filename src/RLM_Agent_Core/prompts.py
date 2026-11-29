"""Strict loading and rendering of model-facing prompt files."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

from .events import EventLogger


_VARIABLE = re.compile(r"{{\s*([A-Za-z_][A-Za-z0-9_]*)\s*}}")

REQUIRED_PROMPTS = (
    "system.txt",
    "compaction/system.template.txt",
    "compaction/degraded.template.txt",
    "compaction/wrapper.template.txt",
    "runtime/budget.template.txt",
    "runtime/cost_unavailable.template.txt",
    "runtime/soft_turn_finalization.txt",
    "runtime/cell_timeout.txt",
    "runtime/cell_timeout_unresponsive.txt",
    "runtime/clean_kernel_restart.txt",
    "runtime/partial_checkpoint_restore.template.txt",
    "runtime/checkpoint_operation_recovery.template.txt",
    "runtime/invalid_ipython_arguments.txt",
    "runtime/unknown_provider_tool.template.txt",
    "runtime/empty_cell_result.txt",
    "runtime/host_tools_disabled_finalization.txt",
    "runtime/kernel_not_running.txt",
    "runtime/kernel_died.txt",
    "runtime/cell_activation_failed.txt",
    "runtime/broker_connection_closed.txt",
    "runtime/broker_inactive_cell.txt",
    "runtime/broker_failure.txt",
    "runtime/output_continuation.txt",
    "runtime/reasoning_truncated.txt",
    "runtime/output_truncated.template.txt",
    "runtime/output_continuation_protocol_error.txt",
    "runtime/output_blocked.txt",
    "runtime/compaction_disabled.txt",
    "runtime/compaction_recursive_limit.template.txt",
    "runtime/compaction_total_limit.template.txt",
    "runtime/compaction_no_progress.template.txt",
    "runtime/compaction_input_unfit.txt",
    "runtime/compaction_internal_error.template.txt",
    "runtime/answer_validation_failed.template.txt",
    "runtime/unsupported_finish_reason.template.txt",
    "tools/ipython.txt",
)


class PromptStore:
    def __init__(self, root: Path, logger: EventLogger | None = None) -> None:
        self.root = root.resolve()
        self.logger = logger
        self._cache: dict[str, str] = {}

    def validate_required(self) -> None:
        # Fail at startup instead of during a later agent turn.
        for name in REQUIRED_PROMPTS:
            self.load(name)

    def load(self, name: str) -> str:
        path = self._resolve(name)
        key = path.relative_to(self.root).as_posix()
        if key in self._cache:
            return self._cache[key]
        try:
            text = path.read_text(encoding="utf-8").rstrip("\n")
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"required RLM prompt is missing: {key}") from exc
        if not text:
            raise ValueError(f"RLM prompt is empty: {key}")
        self._cache[key] = text
        if self.logger:
            self.logger.append(
                "prompt_loaded",
                prompt_path=key,
                prompt_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        return text

    def render(self, name: str, **variables: Any) -> str:
        template = self.load(name)
        expected = set(_VARIABLE.findall(template))
        supplied = set(variables)
        if expected != supplied:
            missing = sorted(expected - supplied)
            extra = sorted(supplied - expected)
            details = []
            if missing:
                details.append("missing=" + ",".join(missing))
            if extra:
                details.append("unexpected=" + ",".join(extra))
            raise ValueError(f"prompt variables for {name} do not match template: {'; '.join(details)}")
        return _VARIABLE.sub(lambda match: str(variables[match.group(1)]), template)

    def _resolve(self, name: str) -> Path:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"prompt path must stay within prompt root: {name!r}")
        path = (self.root / relative).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError(f"prompt path must stay within prompt root: {name!r}")
        return path
