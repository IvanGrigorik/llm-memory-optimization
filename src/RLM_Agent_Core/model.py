"""Small LiteLLM boundary with normalized responses and retry policy."""

from __future__ import annotations

import json
import math
import os
import random
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Callable, NoReturn

from .config import ModelConfig
from .events import EventLogger


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning_content: str | None = None
    thinking_blocks: list[dict[str, Any]] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    cost: float | None = None
    cost_source: str | None = None
    cost_error: str | None = None
    stop_reason: str | None = None
    raw: Any = None


class ModelError(RuntimeError):
    pass


class RateLimitExhausted(ModelError):
    pass


class ModelContextOverflow(ModelError):
    pass


RETRY_DEADLINE_SECONDS = 300.0
INITIAL_RETRY_BACKOFF_SECONDS = 5.0


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    raw = headers.get("retry-after") if headers is not None and hasattr(headers, "get") else None
    if raw is None and headers is not None and hasattr(headers, "get"):
        raw = headers.get("Retry-After")
    if raw is None:
        raw = getattr(exc, "retry_after", None)
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(raw))
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


class ModelClient:
    """Provider-independent synchronous completion client."""

    def __init__(
        self,
        config: ModelConfig,
        logger: EventLogger | None = None,
        completion_fn: Callable[..., Any] | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.logger = logger
        self._completion_fn = completion_fn
        self.provider = config.provider_model.partition("/")[0]

    def _completion(self, **kwargs: Any) -> Any:
        if self._completion_fn is None:
            try:
                from litellm import completion
            except ImportError as exc:
                raise ModelError("LiteLLM is not installed") from exc
            self._completion_fn = completion
        if self.provider == "openai" and (base_url := os.environ.get("RLM_INFERENCE_BASE_URL")):
            kwargs.setdefault("api_base", base_url)
            kwargs.setdefault("api_key", os.environ.get("RLM_INFERENCE_API_KEY", "EMPTY"))
        # Retry here so every provider follows the same policy.
        kwargs.setdefault("num_retries", 0)
        return self._completion_fn(**kwargs)

    @staticmethod
    def _classify(exc: Exception) -> str:
        name = type(exc).__name__.lower()
        message = str(exc).lower()
        status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        if "context" in name and ("window" in message or "length" in message):
            return "context_overflow"
        if "context_length" in message or "maximum context" in message or "too many tokens" in message:
            return "context_overflow"
        if status == 429 or "ratelimit" in name:
            return "rate_limit"
        if status in {408, 409} or (isinstance(status, int) and status >= 500):
            return "retryable"
        if any(part in name for part in ("timeout", "connection", "serviceunavailable")):
            return "retryable"
        return "non_retryable"

    def _raise_retry_deadline(
        self,
        exc: Exception,
        *,
        category: str,
        attempt: int,
        started: float,
    ) -> NoReturn:
        elapsed = time.monotonic() - started
        if category == "rate_limit":
            if self.logger:
                self.logger.append(
                    "rate_limit_exhausted",
                    attempt=attempt,
                    elapsed_seconds=elapsed,
                    retry_deadline_seconds=RETRY_DEADLINE_SECONDS,
                )
            raise RateLimitExhausted(
                f"provider could not recover within the {RETRY_DEADLINE_SECONDS:g}-second retry deadline: {exc}"
            ) from exc
        raise ModelError(
            f"retryable model request failed within the {RETRY_DEADLINE_SECONDS:g}-second retry deadline: {exc}"
        ) from exc

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        purpose: str = "agent",
        max_output_tokens: int | None = None,
        turn: int | None = None,
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": self.config.provider_model,
            "messages": messages,
            "stream": False,
        }
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        baseten = self.provider == "baseten"
        if baseten and self.config.provider_model == "baseten/openai/moonshotai/Kimi-K2.6":
            kwargs["extra_body"] = {
                "chat_template_args": {"enable_thinking": self.config.reasoning_effort != "none"}
            }
        elif self._supports_reasoning_effort():
            kwargs["reasoning_effort"] = self.config.reasoning_effort
            if self.config.provider_model == "fireworks_ai/accounts/fireworks/models/kimi-k3" or baseten:
                kwargs["allowed_openai_params"] = ["reasoning_effort"]
        if self.provider == "fireworks_ai":
            kwargs["reasoning_history"] = "preserved"
        if tools:
            kwargs["tools"] = tools
        output_limit = max_output_tokens or self.config.max_output_tokens
        if output_limit is not None:
            kwargs["max_tokens"] = output_limit

        # Requests and waits share one five-minute deadline.
        started = time.monotonic()
        attempt = 0
        backoff = INITIAL_RETRY_BACKOFF_SECONDS
        rate_limit_failures = 0
        last_retry_error: Exception | None = None
        last_retry_category = "retryable"
        while True:
            attempt += 1
            request_id = f"model-{uuid.uuid4().hex}"
            request_kwargs = dict(kwargs)
            raw: Any = None
            remaining = RETRY_DEADLINE_SECONDS - (time.monotonic() - started)
            if remaining <= 0:
                assert last_retry_error is not None
                self._raise_retry_deadline(
                    last_retry_error,
                    category=last_retry_category,
                    attempt=attempt - 1,
                    started=started,
                )
            configured_timeout = self.config.request_timeout_seconds
            request_kwargs["timeout"] = min(configured_timeout, remaining) if configured_timeout > 0 else remaining
            if self.logger:
                self.logger.append(
                    "model.request",
                    _spill_large=True,
                    request_id=request_id,
                    purpose=purpose,
                    turn=turn,
                    attempt=attempt,
                    model=request_kwargs.get("model"),
                    messages=request_kwargs.get("messages"),
                    tools=request_kwargs.get("tools"),
                    parameters={
                        key: value
                        for key, value in request_kwargs.items()
                        if key not in {"model", "messages", "tools"}
                    },
                )
            attempt_started = time.monotonic()
            try:
                raw = self._completion(**request_kwargs)
                response = self._normalize(raw)
                if self.logger:
                    self.logger.append(
                        "model.response",
                        _spill_large=True,
                        request_id=request_id,
                        provider_request_id=_get(raw, "id"),
                        purpose=purpose,
                        turn=turn,
                        attempt=attempt,
                        model=self.config.provider_model,
                        text=response.text,
                        reasoning_content=response.reasoning_content,
                        thinking_blocks=response.thinking_blocks,
                        tool_calls=[
                            {"id": call.id, "name": call.name, "arguments": call.arguments}
                            for call in response.tool_calls
                        ],
                        usage=response.usage,
                        cost=response.cost,
                        cost_source=response.cost_source,
                        cost_error=response.cost_error,
                        stop_reason=response.stop_reason,
                        duration_seconds=time.monotonic() - attempt_started,
                        elapsed_seconds=time.monotonic() - started,
                        raw_response=raw,
                    )
                    if rate_limit_failures:
                        self.logger.append(
                            "rate_limit_recovered",
                            attempt=attempt,
                            failures=rate_limit_failures,
                            elapsed_seconds=time.monotonic() - started,
                        )
                    self.logger.append(
                        "model_completed",
                        purpose=purpose,
                        attempt=attempt,
                        duration_seconds=time.monotonic() - started,
                        usage=response.usage,
                        cost=response.cost,
                        cost_source=response.cost_source,
                        cost_error=response.cost_error,
                        stop_reason=response.stop_reason,
                        reasoning_content_chars=len(response.reasoning_content or ""),
                        thinking_blocks=len(response.thinking_blocks or []),
                    )
                return response
            except Exception as exc:
                category = self._classify(exc)
                if self.logger:
                    self.logger.append(
                        "model.error",
                        _spill_large=True,
                        request_id=request_id,
                        purpose=purpose,
                        turn=turn,
                        attempt=attempt,
                        category=category,
                        error=f"{type(exc).__name__}: {exc}",
                        duration_seconds=time.monotonic() - attempt_started,
                        elapsed_seconds=time.monotonic() - started,
                        raw_response=raw,
                    )
                    self.logger.append(
                        "model_failed",
                        purpose=purpose,
                        attempt=attempt,
                        category=category,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                if category == "context_overflow":
                    raise ModelContextOverflow(str(exc)) from exc
                if category not in {"rate_limit", "retryable"}:
                    raise ModelError(str(exc)) from exc
                last_retry_error = exc
                last_retry_category = category
                if category == "rate_limit":
                    rate_limit_failures += 1
                    if self.logger:
                        self.logger.append("rate_limit_received", attempt=attempt, purpose=purpose)
                remaining = RETRY_DEADLINE_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    self._raise_retry_deadline(exc, category=category, attempt=attempt, started=started)
                # Jitter prevents many workers from retrying together.
                jittered_backoff = random.uniform(backoff / 2.0, backoff)
                retry_after = _retry_after_seconds(exc) if category == "rate_limit" else None
                # A provider's Retry-After value is a minimum wait.
                delay = max(jittered_backoff, retry_after or 0.0)
                if delay >= remaining:
                    self._raise_retry_deadline(exc, category=category, attempt=attempt, started=started)
                if self.logger:
                    self.logger.append(
                        "model.retry",
                        request_id=request_id,
                        purpose=purpose,
                        turn=turn,
                        attempt=attempt,
                        category=category,
                        delay_seconds=delay,
                        retry_after_seconds=retry_after,
                        remaining_seconds=remaining,
                    )
                    self.logger.append(
                        "model_retry_scheduled",
                        purpose=purpose,
                        attempt=attempt,
                        category=category,
                        delay_seconds=delay,
                        retry_after_seconds=retry_after,
                        remaining_seconds=remaining,
                    )
                time.sleep(delay)
                backoff *= 2.0

    def _supports_reasoning_effort(self) -> bool:
        if self.provider == "baseten":
            return self.config.provider_model in {
                "baseten/openai/gpt-oss-120b",
                "baseten/openai/deepseek-ai/DeepSeek-V4-Flash-0731",
                "baseten/deepseek-ai/DeepSeek-V4.1-Flash",
                "baseten/moonshotai/Kimi-K3",
            }
        if self.provider in {"fireworks_ai", "anthropic"}:
            return True
        try:
            from litellm import get_supported_openai_params

            return "reasoning_effort" in (get_supported_openai_params(model=self.config.provider_model) or [])
        except Exception:
            return False

    def _normalize(self, raw: Any) -> ModelResponse:
        # Convert provider-specific responses into one internal shape.
        choices = _get(raw, "choices", [])
        if not choices:
            raise ModelError("provider returned no choices")
        choice = choices[0]
        message = _get(choice, "message", {})
        reasoning_content = _get(message, "reasoning_content")
        if reasoning_content is None:
            reasoning_content = _get(_get(message, "provider_specific_fields", {}) or {}, "reasoning_content")
        if not isinstance(reasoning_content, str):
            reasoning_content = None
        raw_thinking = _get(message, "thinking_blocks")
        if raw_thinking is None:
            raw_thinking = _get(_get(message, "provider_specific_fields", {}) or {}, "thinking_blocks")
        thinking_blocks = _plain_blocks(raw_thinking)
        calls: list[ToolCall] = []
        for raw_call in _get(message, "tool_calls", []) or []:
            function = _get(raw_call, "function", {})
            arguments = _get(function, "arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"_malformed": arguments}
            if not isinstance(arguments, dict):
                arguments = {"_malformed": arguments}
            calls.append(
                ToolCall(
                    id=str(_get(raw_call, "id", f"call-{len(calls) + 1}")),
                    name=str(_get(function, "name", "")),
                    arguments=arguments,
                )
            )
        usage = _plain_usage(_get(raw, "usage", {}) or {})
        hidden = _get(raw, "_hidden_params", {}) or {}
        cost = hidden.get("response_cost") if isinstance(hidden, dict) else None
        cost_source = "provider_reported" if _valid_cost(cost) else None
        cost_error: str | None = None
        if cost_source is None:
            try:
                from litellm import completion_cost

                cost = completion_cost(completion_response=raw, model=self.config.provider_model)
                if not _valid_cost(cost):
                    raise ValueError(f"LiteLLM returned invalid cost: {cost!r}")
                cost_source = "litellm_calculated"
            except Exception as exc:
                cost = None
                cost_error = f"{type(exc).__name__}: {exc}"
        return ModelResponse(
            text=_get(message, "content", "") or "",
            tool_calls=calls,
            reasoning_content=reasoning_content,
            thinking_blocks=thinking_blocks,
            usage=usage,
            cost=cost,
            cost_source=cost_source,
            cost_error=cost_error,
            stop_reason=_get(choice, "finish_reason"),
            raw=raw,
        )


def ipython_tool_schema(description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "ipython",
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }


def _valid_cost(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _plain_blocks(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ModelError("provider returned invalid thinking_blocks")
    output: list[dict[str, Any]] = []
    for block in value:
        if hasattr(block, "model_dump"):
            block = block.model_dump()
        if not isinstance(block, dict):
            raise ModelError("provider returned invalid thinking block")
        output.append(dict(block))
    return output or None


def _plain_usage(value: Any) -> dict[str, Any]:
    """Preserve LiteLLM usage details in one provider-independent mapping."""

    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            value = model_dump(mode="json")
        except TypeError:
            value = model_dump()
    if isinstance(value, Mapping):
        usage = dict(value)
    else:
        usage = {
            key: _get(value, key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if _get(value, key) is not None
        }

    reasoning_tokens = usage.get("reasoning_tokens")
    for details_name in ("completion_tokens_details", "output_tokens_details"):
        if reasoning_tokens is not None:
            break
        details = usage.get(details_name)
        reasoning_tokens = _get(details, "reasoning_tokens")
    if isinstance(reasoning_tokens, int) and not isinstance(reasoning_tokens, bool) and reasoning_tokens >= 0:
        usage["reasoning_tokens"] = reasoning_tokens
    return usage
