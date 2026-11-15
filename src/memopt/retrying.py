"""Explicit model-request retry policy; provider SDK retries remain disabled."""
from __future__ import annotations

from datetime import timezone
from email.utils import parsedate_to_datetime
import math
import random
import time


DEFAULT_RETRIES = {"enabled": True, "max_attempts": 3,
                   "initial_delay_seconds": 2.0, "max_delay_seconds": 30.0,
                   # null keeps exponential doubling with jitter; a number adds
                   # that many seconds per retry with no jitter (1, 3, 5, 7, ...).
                   "delay_step_seconds": None}


def retry_settings(model: dict) -> dict:
    settings = model.get("retries", {})
    if not isinstance(settings, dict):
        raise ValueError("model.retries must be a configuration mapping")
    if set(settings) - set(DEFAULT_RETRIES):
        raise ValueError("Unknown model.retries settings: " + ", ".join(sorted(set(settings) - set(DEFAULT_RETRIES))))
    policy = {**DEFAULT_RETRIES, **settings}
    if type(policy["enabled"]) is not bool:
        raise ValueError("model.retries.enabled must be a boolean")
    attempts = policy["max_attempts"]
    if type(attempts) is not int or attempts < 1:
        raise ValueError("model.retries.max_attempts must be a positive integer")
    for field in ("initial_delay_seconds", "max_delay_seconds"):
        value = policy[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"model.retries.{field} must be positive and finite")
    step = policy["delay_step_seconds"]
    if step is not None and (isinstance(step, bool) or not isinstance(step, (int, float))
                             or not math.isfinite(step) or step <= 0):
        raise ValueError("model.retries.delay_step_seconds must be null or positive and finite")
    if policy["max_delay_seconds"] < policy["initial_delay_seconds"]:
        raise ValueError("model.retries.max_delay_seconds must be at least initial_delay_seconds")
    return policy


def status_code(error: Exception) -> int | None:
    code = getattr(error, "status_code", None)
    if code is None:
        code = getattr(getattr(error, "response", None), "status_code", None)
    return code if type(code) is int else None


def is_transient(error: Exception) -> bool:
    code = status_code(error)
    if code is not None:
        return code in {408, 429} or 500 <= code <= 599
    # These imports stay off the config-loading path. LiteLLM also maps its
    # transport failures to OpenAI-compatible exceptions/status codes.
    import httpx
    from openai import APIConnectionError

    return isinstance(error, (TimeoutError, ConnectionError, APIConnectionError,
                              httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))


def _retry_after(error: Exception) -> float:
    # LiteLLM may wrap an SDK response and retain headers on the exception.
    value, seen, current = None, set(), error
    while current is not None and id(current) not in seen and value is None:
        seen.add(id(current))
        response = getattr(current, "response", None)
        for headers in (getattr(response, "headers", None), getattr(current, "headers", None),
                        getattr(current, "litellm_response_headers", None)):
            if headers:
                value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
                if value is not None:
                    break
        current = current.__cause__ or current.__context__
    if value is None:
        return 0.0
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            delay = date.timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return 0.0
    return max(0.0, delay) if math.isfinite(delay) else 0.0


def retry_delay(policy: dict, attempt: int, error: Exception) -> float:
    step = policy.get("delay_step_seconds")
    if step is not None:
        # Fixed-step schedule without jitter; Retry-After remains a minimum.
        delay = min(policy["max_delay_seconds"], policy["initial_delay_seconds"] + step * (attempt - 1))
        return max(delay, _retry_after(error))
    cap = policy["initial_delay_seconds"]
    for _ in range(attempt - 1):
        if cap >= policy["max_delay_seconds"]:
            break
        cap = min(policy["max_delay_seconds"], cap * 2)
    # Equal jitter keeps the exponential delay between half its cap and its cap.
    # A server's Retry-After is a minimum, even when it exceeds the local cap.
    return max(random.uniform(cap / 2, cap), _retry_after(error))
