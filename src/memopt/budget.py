"""Shared experiment accounting around the native model and CUDA tools."""
from __future__ import annotations

import time
from collections.abc import Mapping

from .retrying import is_transient, retry_delay, retry_settings, status_code


class BudgetExceeded(RuntimeError):
    pass


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _reasoning_details(response):
    """Extract only reasoning metadata; never serialize the raw SDK response."""
    usage = _field(response, "usage")
    tokens = _field(_field(usage, "completion_tokens_details"), "reasoning_tokens")
    if tokens is None:
        tokens = _field(usage, "reasoning_tokens")
    if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0):
        raise BudgetExceeded("Model endpoint returned invalid reasoning token usage")
    choices = _field(response, "choices") or []
    message = _field(choices[0], "message") if choices else None
    content = _field(message, "reasoning_content")
    if not isinstance(content, str):
        content = _field(message, "reasoning")
    return tokens, content if isinstance(content, str) else None


class Budget:
    def __init__(self, config: dict, usage: dict | None = None, checkpoint=None, event=None):
        self.config = config
        self.limits = config["limits"]
        self.usage = {"llm_calls": 0, "gpu_invocations": 0, "cost_usd": 0.0,
                      "llm_retries": 0, "llm_failed_attempts": 0,
                      "elapsed_seconds": 0.0, "input_tokens": 0, "output_tokens": 0,
                      "reasoning_tokens": None, "reasoning_tokens_reported_responses": 0,
                      "reasoning_tokens_missing_responses": 0, **(usage or {})}
        self.started = time.monotonic()
        self.prior_seconds = self.usage["elapsed_seconds"]
        self.checkpoint = checkpoint
        self.event = event
        self.model_context = {}

    def snapshot(self) -> dict:
        self.usage["elapsed_seconds"] = self.prior_seconds + time.monotonic() - self.started
        return dict(self.usage)

    def check(self) -> None:
        usage = self.snapshot()
        wall_minutes = self.limits["max_wall_minutes"]
        if wall_minutes is not None and usage["elapsed_seconds"] >= wall_minutes * 60:
            raise BudgetExceeded("Wall-time budget exhausted")
        if usage["cost_usd"] >= self.limits["max_cost_usd"]:
            raise BudgetExceeded("Model cost budget exhausted")

    def remaining_wall_seconds(self) -> float:
        minutes = self.limits["max_wall_minutes"]
        return float("inf") if minutes is None else minutes * 60 - self.snapshot()["elapsed_seconds"]

    def consume(self, counter: str, limit: str) -> None:
        self.check()
        if self.usage[counter] >= self.limits[limit]:
            raise BudgetExceeded(f"{counter} budget exhausted")
        self.usage[counter] += 1
        if self.checkpoint:
            self.checkpoint(self.snapshot())

    def gpu(self) -> None:
        # Executable/process invocations, not hidden profiler replay/kernel launches.
        self.consume("gpu_invocations", "max_gpu_invocations")

    def guard_model(self, model):
        native_generate = model.generate
        rates = self.config["model"]
        policy = retry_settings(rates)
        max_attempts = policy["max_attempts"] if policy["enabled"] else 1
        if any(rates.get(key) is None for key in ("input_cost_per_million", "output_cost_per_million")):
            raise ValueError("Set model input/output cost per million tokens to enforce the cost budget (0 for a free endpoint)")

        def generate(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                self.consume("llm_calls", "max_llm_calls")
                if attempt > 1:
                    self.usage["llm_retries"] += 1
                    if self.checkpoint:
                        self.checkpoint(self.snapshot())
                attempt_kwargs = dict(kwargs)
                if "timeout" in rates:
                    remaining = self.remaining_wall_seconds()
                    if remaining <= 0:
                        raise BudgetExceeded("Wall-time budget exhausted")
                    attempt_kwargs["timeout"] = min(float(rates["timeout"]),
                                                    float(kwargs.get("timeout", rates["timeout"])), remaining)
                    # With streaming, timeout only limits time without data;
                    # the deadline keeps the whole request inside the wall budget.
                    if rates.get("stream") and remaining != float("inf"):
                        attempt_kwargs["deadline_seconds"] = remaining
                try:
                    response = native_generate(*args, **attempt_kwargs)
                    break
                except BudgetExceeded:
                    raise
                except Exception as error:
                    self.usage["llm_failed_attempts"] += 1
                    if self.checkpoint:
                        self.checkpoint(self.snapshot())
                    retryable = is_transient(error)
                    if self.event:
                        self.event("llm_request_failed", **self.model_context,
                                   call_index=self.usage["llm_calls"], attempt=attempt,
                                   max_attempts=max_attempts, model_id=rates.get("model_id"),
                                   error_type=type(error).__name__, status_code=status_code(error),
                                   retryable=retryable, usage_reported=False)
                    self.check()
                    if not retryable or attempt == max_attempts:
                        raise
                    if self.usage["llm_calls"] >= self.limits["max_llm_calls"]:
                        raise BudgetExceeded("llm_calls budget exhausted") from error
                    delay = retry_delay(policy, attempt, error)
                    remaining = self.remaining_wall_seconds()
                    if delay >= remaining:
                        raise BudgetExceeded("Wall-time budget cannot accommodate API retry backoff") from error
                    if self.event:
                        self.event("llm_retry", **self.model_context, call_index=self.usage["llm_calls"],
                                   next_attempt=attempt + 1, max_attempts=max_attempts, delay_seconds=delay)
                    # Check budgets during long server-directed waits as well.
                    while delay > 0:
                        self.check()
                        remaining = self.remaining_wall_seconds()
                        if remaining <= 0:
                            raise BudgetExceeded("Wall-time budget exhausted")
                        chunk = min(delay, 5.0, remaining)
                        time.sleep(chunk)
                        delay -= chunk
                    self.check()
            usage = _field(response, "usage")
            if usage is not None:
                from types import SimpleNamespace
                usage = SimpleNamespace(input_tokens=_field(usage, "prompt_tokens"), output_tokens=_field(usage, "completion_tokens"))
            if usage is None:
                raise BudgetExceeded("Model endpoint omitted token usage; cannot enforce cost budget")
            for key in ("input_tokens", "output_tokens"):
                value = getattr(usage, key, None)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise BudgetExceeded("Model endpoint returned invalid token usage")
            reasoning_tokens, reasoning_content = _reasoning_details(response)
            for key in ("input_tokens", "output_tokens"):
                value = getattr(usage, key)
                self.usage[key] += value
            if reasoning_tokens is None:
                self.usage["reasoning_tokens_missing_responses"] += 1
            else:
                self.usage["reasoning_tokens"] = (self.usage["reasoning_tokens"] or 0) + reasoning_tokens
                self.usage["reasoning_tokens_reported_responses"] += 1
            # Reasoning is a subset of provider completion tokens, not an extra charge.
            self.usage["cost_usd"] += (usage.input_tokens * rates["input_cost_per_million"]
                                      + usage.output_tokens * rates["output_cost_per_million"]) / 1e6
            if self.checkpoint:
                self.checkpoint(self.snapshot())
            if self.event:
                self.event("llm_response", **self.model_context, call_index=self.usage["llm_calls"],
                           model_id=rates.get("model_id"), reasoning_effort=rates.get("reasoning_effort"),
                           input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                           reasoning_tokens=reasoning_tokens, reasoning_tokens_reported=reasoning_tokens is not None,
                           reasoning_content=reasoning_content)
            try:
                self.check()
            except BudgetExceeded as error:
                # Preserve the last billed response in the partial trace, but do
                # not execute its tools after the experiment budget is spent.
                error.response = response
                raise
            return response

        model.generate = generate
        return model
