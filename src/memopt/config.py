"""Small configuration merge/validation layer for experiment-specific settings."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

import yaml

from .strategies import catalog_source, show_catalog
from .retrying import retry_settings


def deep_merge(base: dict, update: dict) -> dict:
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _read(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML configuration: {path}") from error
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return value


def _no_credentials(value, location: str = "config") -> None:
    if isinstance(value, dict):
        forbidden = {"api_key", "authorization", "access_token", "refresh_token", "password", "client_secret", "secret", "token"}
        for key, child in value.items():
            name = str(key).lower()
            if name in forbidden or name.endswith("_api_key"):
                raise ValueError(f"Inline credentials are forbidden at {location}.{key}; use environment variables")
            _no_credentials(child, f"{location}.{key}")
    elif isinstance(value, list):
        for child in value:
            _no_credentials(child, location)


def _number(value, field: str, minimum: float, integer: bool = False, strict: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite {'integer' if integer else 'number'}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{field} must be {'greater than' if strict else 'at least'} {minimum}")


def validate_config(config: dict) -> dict:
    _no_credentials(config)
    catalog_source(config)
    for group in ("model", "limits", "timeouts", "timing", "agent_steps", "profiling"):
        if not isinstance(config.get(group), dict):
            raise ValueError(f"{group} must be a configuration mapping")
    if config.get("mode") not in ("source_only", "profiler_guided"):
        raise ValueError("mode must be source_only or profiler_guided")
    method = config.get("method", "two_agent")
    if method not in ("two_agent", "single_agent", "cudaforge"):
        raise ValueError("method must be two_agent (Finder and Fixer), single_agent or cudaforge")
    if method == "cudaforge" and ((config.get("rlm") or {}).get("enabled") or config.get("mode") != "profiler_guided"):
        raise ValueError("method cudaforge needs mode profiler_guided and no rlm")
    if config.get("sanitizer", "required") not in ("required", "memcheck", "off"):
        raise ValueError("sanitizer must be required, memcheck or off")
    if not re.fullmatch(r"sm_[0-9]+", str(config.get("cuda_arch", ""))):
        raise ValueError("cuda_arch must have the form sm_80")
    integers = ("max_rounds", "max_llm_calls", "max_gpu_invocations")
    for name in integers:
        _number(config["limits"].get(name), f"limits.{name}", 1, integer=True)
    if "max_kernel_revisions_per_round" in config["limits"]:
        raise ValueError("limits.max_kernel_revisions_per_round was replaced by limits.max_repairs")
    _number(config["limits"].get("max_repairs"), "limits.max_repairs", 0, integer=True)
    if config["limits"].get("max_wall_minutes") is not None:
        _number(config["limits"]["max_wall_minutes"], "limits.max_wall_minutes", 0, strict=True)
    _number(config["limits"].get("max_cost_usd"), "limits.max_cost_usd", 0, strict=True)
    for name in ("build", "check", "timing", "profile"):
        _number(config["timeouts"].get(name), f"timeouts.{name}", 0, strict=True)
    for role in (("single_agent",) if method == "single_agent" else ("finder", "fixer")):
        _number(config["agent_steps"].get(role), f"agent_steps.{role}", 1, integer=True)
    rlm = config.get("rlm", {"enabled": False})
    if not isinstance(rlm, dict) or type(rlm.get("enabled", False)) is not bool:
        raise ValueError("rlm.enabled must be a boolean")
    if rlm.get("enabled"):
        if type(rlm.get("persistent_finder", False)) is not bool:
            raise ValueError("rlm.persistent_finder must be a boolean")
        if rlm.get("persistent_finder") and method != "two_agent":
            raise ValueError("rlm.persistent_finder needs method two_agent")
        if type(rlm.get("report_strategies", False)) is not bool:
            raise ValueError("rlm.report_strategies must be a boolean")
        if rlm.get("report_strategies") and method == "two_agent" and not rlm.get("persistent_finder"):
            raise ValueError("rlm.report_strategies needs method single_agent or rlm.persistent_finder")
        if method == "single_agent" and not show_catalog(config):
            raise ValueError("rlm.enabled with method single_agent needs strategy_guidance.show_catalog: true")
        if not isinstance(rlm.get("kernel_python"), str) or not rlm["kernel_python"].strip():
            raise ValueError("rlm.kernel_python must name the kernel interpreter")
        _number(rlm.get("context_window"), "rlm.context_window", 32768, integer=True)
    for name, minimum in (("warmups", 0), ("batches", 1), ("samples_per_batch", 1)):
        _number(config["timing"].get(name), f"timing.{name}", minimum, integer=True)
    model = config["model"]
    retry_settings(model)
    if model.get("model_id") is not None and (not isinstance(model["model_id"], str) or not model["model_id"].strip()):
        raise ValueError("model.model_id must be a nonempty string or null")
    _number(model.get("timeout"), "model.timeout", 0, strict=True)
    if model.get("stream") is not None and type(model["stream"]) is not bool:
        raise ValueError("model.stream must be a boolean")
    _number(model.get("max_tokens"), "model.max_tokens", 1, integer=True)
    if model.get("reasoning_effort") not in (None, "none", "low", "medium", "high"):
        raise ValueError("model.reasoning_effort must be none, low, medium, high, or null")
    for name in ("input_cost_per_million", "output_cost_per_million"):
        if model.get(name) is not None:
            _number(model[name], f"model.{name}", 0)
    if model.get("api_key_env") is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(model["api_key_env"])):
        raise ValueError("model.api_key_env must name an environment variable")
    if model.get("api_base"):
        if not isinstance(model["api_base"], str):
            raise ValueError("model.api_base must be an HTTP(S) base URL")
        url = urlsplit(model["api_base"])
        if url.scheme not in ("http", "https") or not url.netloc or url.username or url.password or url.query or url.fragment:
            raise ValueError("model.api_base must be an HTTP(S) base URL without credentials, query or fragment")
    return config


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    default = Path(__file__).with_name("default.yaml")
    if not default.is_file():
        default = Path(__file__).resolve().parents[2] / "configs/default.yaml"
    result = _read(default)
    if path is not None:
        result = deep_merge(result, _read(Path(path)))
    if overrides:
        result = deep_merge(result, overrides)
    return validate_config(result)
