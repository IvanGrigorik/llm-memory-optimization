"""Configuration for the standalone RLM core."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# The only sandbox profile: Landlock-confined files and no kernel networking.
SandboxProfile = Literal["constrained"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
FIREWORKS_REASONING_EFFORTS = REASONING_EFFORTS - {"minimal"}


def _default_prompt_directory() -> Path:
    return Path(__file__).resolve().parent / "runtime_prompts"


@dataclass(slots=True)
class ModelConfig:
    provider_model: str
    context_window: int
    reserve_tokens: int = 16_384
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 120.0
    reasoning_effort: ReasoningEffort = "xhigh"
    temperature: float | None = None

    def validate(self) -> None:
        if not self.provider_model:
            raise ValueError("model.provider_model is required")
        if self.reasoning_effort not in REASONING_EFFORTS:
            allowed = ", ".join(sorted(REASONING_EFFORTS))
            raise ValueError(f"model.reasoning_effort must be one of: {allowed}")
        self._validate_supported_reasoning()
        if self.context_window <= self.reserve_tokens:
            raise ValueError("model.context_window must exceed model.reserve_tokens")
        if self.temperature is not None and self.temperature < 0:
            raise ValueError("model.temperature cannot be negative")
        if self.reserve_tokens <= 0:
            raise ValueError("model.reserve_tokens must be positive")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError("model.max_output_tokens must be positive when configured")
        if self.request_timeout_seconds < 0:
            raise ValueError("model.request_timeout_seconds cannot be negative")

    def _validate_supported_reasoning(self) -> None:
        provider = self.provider_model.partition("/")[0]
        if provider == "fireworks_ai":
            if self.reasoning_effort not in FIREWORKS_REASONING_EFFORTS:
                supported = ", ".join(sorted(FIREWORKS_REASONING_EFFORTS))
                raise ValueError(
                    f"model {self.provider_model!r} does not support "
                    f"reasoning_effort={self.reasoning_effort!r}; supported efforts: {supported}"
                )
            return
        if provider != "anthropic":
            return
        try:
            from litellm import get_model_info, get_supported_openai_params

            supported = get_supported_openai_params(model=self.provider_model) or []
            info = get_model_info(model=self.provider_model)
        except Exception as exc:
            raise ValueError(
                "model reasoning capability is unknown for "
                f"{self.provider_model!r} with reasoning_effort={self.reasoning_effort!r}; "
                "use a LiteLLM model with declared reasoning_effort support"
            ) from exc
        if "reasoning_effort" not in supported or info.get("supports_reasoning") is not True:
            raise ValueError(f"model does not support reasoning_effort: {self.provider_model}")
        capability = {
            "none": "supports_none_reasoning_effort",
            "minimal": "supports_minimal_reasoning_effort",
            "xhigh": "supports_xhigh_reasoning_effort",
            "max": "supports_max_reasoning_effort",
        }.get(self.reasoning_effort)
        if capability and info.get(capability) is not True:
            raise ValueError(
                f"model {self.provider_model!r} does not support reasoning_effort={self.reasoning_effort!r}"
            )


@dataclass(slots=True)
class KernelConfig:
    cell_timeout_seconds: float = 300.0
    interrupt_grace_seconds: float = 10.0
    checkpoint_timeout_seconds: float = 30.0
    checkpoint_keep_last: int = 3
    max_recovery_cycles: int = 2
    start_timeout_seconds: float = 30.0
    shutdown_grace_seconds: float = 5.0
    max_output_chars: int = 65_536

    def validate(self) -> None:
        positive = {
            "cell_timeout_seconds": self.cell_timeout_seconds,
            "interrupt_grace_seconds": self.interrupt_grace_seconds,
            "checkpoint_timeout_seconds": self.checkpoint_timeout_seconds,
            "checkpoint_keep_last": self.checkpoint_keep_last,
            "max_recovery_cycles": self.max_recovery_cycles,
            "start_timeout_seconds": self.start_timeout_seconds,
            "shutdown_grace_seconds": self.shutdown_grace_seconds,
            "max_output_chars": self.max_output_chars,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"kernel.{name} must be positive")


@dataclass(slots=True)
class RuntimeConfig:
    workspace: Path
    answer_schema: Path
    prompt_directory: Path = field(default_factory=_default_prompt_directory)
    sandbox: SandboxProfile = "constrained"
    tool_concurrency: int = 8
    kernel_python: Path | None = None

    def validate(self) -> None:
        self.workspace = self.workspace.resolve()
        self.answer_schema = self.answer_schema.resolve()
        self.prompt_directory = self.prompt_directory.resolve()
        if self.sandbox != "constrained":
            raise ValueError("runtime.sandbox must be 'constrained', the only supported sandbox")
        if self.tool_concurrency <= 0:
            raise ValueError("runtime.tool_concurrency must be positive")
        if not self.prompt_directory.is_dir():
            raise ValueError(f"runtime.prompt_directory does not exist: {self.prompt_directory}")
        if not self.answer_schema.is_file():
            raise ValueError(f"runtime.answer_schema does not exist: {self.answer_schema}")
        if self.kernel_python is not None:
            absolute = self.kernel_python.absolute()
            if not absolute.is_file():
                raise ValueError(f"runtime.kernel_python does not exist: {absolute}")
            # Preserve the venv interpreter symlink: resolving it loses sys.prefix.
            self.kernel_python = absolute


# Soft limits ask the agent to finish; hard limits stop it.
@dataclass(slots=True)
class LimitsConfig:
    soft_turn_limit: int = 150
    hard_turn_limit: int = 200
    output_continuation_attempts: int = 3
    soft_cost_limit_usd: float = 150.0
    show_cost_in_budget_suffix: bool = True

    def validate(self) -> None:
        for name, value in (
            ("soft_turn_limit", self.soft_turn_limit),
            ("hard_turn_limit", self.hard_turn_limit),
            ("output_continuation_attempts", self.output_continuation_attempts),
        ):
            minimum = -1 if name == "output_continuation_attempts" else 0
            if value < minimum:
                raise ValueError(f"limits.{name} must be at least {minimum}")
        if self.soft_turn_limit and self.hard_turn_limit and self.soft_turn_limit >= self.hard_turn_limit:
            raise ValueError("limits.soft_turn_limit must be smaller than limits.hard_turn_limit")
        if not isinstance(self.show_cost_in_budget_suffix, bool):
            raise ValueError("limits.show_cost_in_budget_suffix must be a boolean")
        if isinstance(self.soft_cost_limit_usd, bool) or not isinstance(self.soft_cost_limit_usd, (int, float)):
            raise ValueError("limits.soft_cost_limit_usd must be a number")
        if not math.isfinite(self.soft_cost_limit_usd):
            raise ValueError("limits.soft_cost_limit_usd must be finite")
        if self.soft_cost_limit_usd < 0 and self.soft_cost_limit_usd != -1:
            raise ValueError("limits.soft_cost_limit_usd must be -1, 0, or positive")


@dataclass(slots=True)
class CompactionConfig:
    keep_recent_tokens: int = 20_000
    summary_max_tokens: int = 6_000
    tool_result_preview_chars: int = 12_000
    compaction_summary_attempts: int = 2
    compaction_recursive_attempts: int = 5
    total_compaction_attempts: int = 20

    def validate(self) -> None:
        values = (
            self.keep_recent_tokens,
            self.summary_max_tokens,
            self.tool_result_preview_chars,
        )
        if any(value <= 0 for value in values):
            raise ValueError("compaction limits must be positive")
        for name, value in (
            ("compaction_summary_attempts", self.compaction_summary_attempts),
            ("compaction_recursive_attempts", self.compaction_recursive_attempts),
            ("total_compaction_attempts", self.total_compaction_attempts),
        ):
            if value < -1:
                raise ValueError(f"compaction.{name} must be -1, 0, or positive")


@dataclass(slots=True)
class RLMConfig:
    model: ModelConfig
    runtime: RuntimeConfig
    kernel: KernelConfig = field(default_factory=KernelConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    run_id: str = "run"
    agent_id: str = "agent"
    role: str = "orchestrator"

    def validate(self) -> None:
        self.model.validate()
        self.runtime.validate()
        self.kernel.validate()
        self.limits.validate()
        self.compaction.validate()
        if not self.run_id.strip() or not self.agent_id.strip() or not self.role.strip():
            raise ValueError("identity run_id, agent_id, and role must not be empty")


_SECTION_KEYS = {
    "identity": {"run_id", "agent_id", "role"},
    "model": {
        "provider_model",
        "context_window",
        "reasoning_effort",
        "reserve_tokens",
        "max_output_tokens",
        "request_timeout_seconds",
        "temperature",
    },
    "runtime": {
        "workspace",
        "answer_schema",
        "prompt_directory",
        "sandbox",
        "kernel_python",
        "tool_concurrency",
    },
    "kernel": {
        "cell_timeout_seconds",
        "interrupt_grace_seconds",
        "checkpoint_timeout_seconds",
        "checkpoint_keep_last",
        "max_recovery_cycles",
        "start_timeout_seconds",
        "shutdown_grace_seconds",
        "max_output_chars",
    },
    "limits": {
        "soft_turn_limit",
        "hard_turn_limit",
        "output_continuation_attempts",
        "soft_cost_limit_usd",
        "show_cost_in_budget_suffix",
    },
    "compaction": {
        "keep_recent_tokens",
        "summary_max_tokens",
        "tool_result_preview_chars",
        "compaction_summary_attempts",
        "compaction_recursive_attempts",
        "total_compaction_attempts",
    },
}

_STRING_FIELDS = {
    "identity": {"run_id", "agent_id", "role"},
    "model": {"provider_model", "reasoning_effort"},
    "runtime": {
        "workspace",
        "answer_schema",
        "prompt_directory",
        "sandbox",
        "kernel_python",
    },
}
_INTEGER_FIELDS = {
    "model": {"context_window", "reserve_tokens", "max_output_tokens"},
    "runtime": {"tool_concurrency"},
    "kernel": {"checkpoint_keep_last", "max_recovery_cycles", "max_output_chars"},
    "limits": {
        "soft_turn_limit",
        "hard_turn_limit",
        "output_continuation_attempts",
    },
    "compaction": {
        "keep_recent_tokens",
        "summary_max_tokens",
        "tool_result_preview_chars",
        "compaction_summary_attempts",
        "compaction_recursive_attempts",
        "total_compaction_attempts",
    },
}
_BOOLEAN_FIELDS = {
    "limits": {"show_cost_in_budget_suffix"},
}
_NUMBER_FIELDS = {
    "model": {"request_timeout_seconds"},
    "kernel": {
        "cell_timeout_seconds",
        "interrupt_grace_seconds",
        "checkpoint_timeout_seconds",
        "start_timeout_seconds",
        "shutdown_grace_seconds",
    },
    "limits": {"soft_cost_limit_usd"},
}


def load_config(path: str | Path) -> RLMConfig:
    """Load a strict TOML configuration, resolving paths from the config file."""
    config_path = Path(path).resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    unknown_sections = sorted(set(raw) - set(_SECTION_KEYS))
    if unknown_sections:
        raise ValueError("unknown config sections: " + ", ".join(unknown_sections))
    for section, values in raw.items():
        if not isinstance(values, dict):
            raise ValueError(f"config section [{section}] must be a table")
        unknown = sorted(set(values) - _SECTION_KEYS[section])
        if unknown:
            raise ValueError(f"unknown keys in [{section}]: " + ", ".join(unknown))
        for key, value in values.items():
            if key in _STRING_FIELDS.get(section, set()) and not isinstance(value, str):
                raise ValueError(f"config field {section}.{key} must be a string")
            if key in _INTEGER_FIELDS.get(section, set()) and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"config field {section}.{key} must be an integer")
            if key in _NUMBER_FIELDS.get(section, set()) and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise ValueError(f"config field {section}.{key} must be a number")
            if key in _BOOLEAN_FIELDS.get(section, set()) and not isinstance(value, bool):
                raise ValueError(f"config field {section}.{key} must be a boolean")
    for section in ("identity", "model", "runtime"):
        if section not in raw:
            raise ValueError(f"missing required config section [{section}]")
    for field_name in ("run_id", "agent_id", "role"):
        if field_name not in raw["identity"]:
            raise ValueError(f"missing required config field identity.{field_name}")
    for field_name in ("provider_model", "context_window", "reasoning_effort"):
        if field_name not in raw["model"]:
            raise ValueError(f"missing required config field model.{field_name}")
    for field_name in ("workspace", "answer_schema", "prompt_directory"):
        if field_name not in raw["runtime"]:
            raise ValueError(f"missing required config field runtime.{field_name}")

    base = config_path.parent
    runtime_values = dict(raw["runtime"])
    for name in ("workspace", "answer_schema", "prompt_directory", "kernel_python"):
        value = runtime_values.get(name)
        if name == "kernel_python" and isinstance(value, str) and not value.strip():
            runtime_values[name] = None
            continue
        if value is not None:
            candidate = Path(value).expanduser()
            candidate = candidate if candidate.is_absolute() else base / candidate
            runtime_values[name] = candidate.absolute() if name.endswith("_python") else candidate.resolve()

    identity = raw["identity"]
    config = RLMConfig(
        model=ModelConfig(**raw["model"]),
        runtime=RuntimeConfig(**runtime_values),
        kernel=KernelConfig(**raw.get("kernel", {})),
        limits=LimitsConfig(**raw.get("limits", {})),
        compaction=CompactionConfig(**raw.get("compaction", {})),
        run_id=identity["run_id"],
        agent_id=identity["agent_id"],
        role=identity["role"],
    )
    config.validate()
    return config
