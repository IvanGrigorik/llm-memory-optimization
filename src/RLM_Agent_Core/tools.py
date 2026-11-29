"""Trusted host-side tool registry."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import Any, Callable


@dataclass(frozen=True, slots=True)
class RunContext:
    role: str
    mode: str = "ground_truth"
    cutoff_date: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    handler: Callable[..., Any]
    description: str
    roles: frozenset[str] = frozenset({"orchestrator", "subagent"})
    signature: str | None = None

    @property
    def public_signature(self) -> str:
        if self.signature:
            return self.signature
        parameters = []
        for parameter in inspect.signature(self.handler).parameters.values():
            if parameter.name == "run_context":
                continue
            parameters.append(parameter.replace(annotation=inspect.Parameter.empty))
        return str(inspect.Signature(parameters))

    def invoke(self, arguments: dict[str, Any], context: RunContext) -> Any:
        # Binding catches missing or unexpected arguments before the tool runs.
        signature = inspect.signature(self.handler)
        extra = {"run_context": context} if "run_context" in signature.parameters else {}
        bound = signature.bind(**arguments, **extra)
        return self.handler(*bound.args, **bound.kwargs)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name.isidentifier() or spec.name.startswith("_"):
            raise ValueError(f"invalid tool name: {spec.name!r}")
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool: {spec.name}")
        self._tools[spec.name] = spec

    def allowed_tools(self, role: str, run_context: RunContext) -> list[ToolSpec]:
        del run_context
        return [spec for spec in self._tools.values() if role in spec.roles]

    def get_allowed(self, name: str, role: str, run_context: RunContext) -> ToolSpec | None:
        spec = self._tools.get(name)
        return spec if spec and role in spec.roles else None
