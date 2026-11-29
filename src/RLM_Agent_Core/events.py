"""Append-only, sanitized JSONL event logging."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import uuid
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

_SECRET_KEYS = {
    "api_key",
    "apikey",
    "accesstoken",
    "authorization",
    "bearer_token",
    "bearertoken",
    "client_secret",
    "clientsecret",
    "cookie",
    "id_token",
    "idtoken",
    "password",
    "proxy_authorization",
    "refresh_token",
    "refreshtoken",
    "secret",
    "set_cookie",
    "token",
    "x_api_key",
    "xapikey",
}
_SECRET_SUFFIXES = ("_api_key", "_password", "_secret", "_token")
_CONTEXT_KEYS = ("run_id", "case_id", "stage_id", "agent_id")


def _normalized_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")


def _is_secret_key(key: str) -> bool:
    normalized = _normalized_key(key)
    parts = set(normalized.split("_"))
    return (
        normalized in _SECRET_KEYS
        or normalized.endswith(_SECRET_SUFFIXES)
        or "api_key" in normalized
        or bool(parts & {"authorization", "cookie", "password", "secret", "token"})
    )


def _sanitize(value: Any, key: str = "") -> Any:
    """Return a JSON-safe value with common credential fields removed."""

    if key and _is_secret_key(key):
        return "[REDACTED]"
    if is_dataclass(value) and not isinstance(value, type):
        return _sanitize(asdict(value), key)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _sanitize(model_dump(mode="json"), key)
        except Exception:
            try:
                return _sanitize(model_dump(), key)
            except Exception:
                return repr(value)
    if isinstance(value, Mapping):
        return {str(k): _sanitize(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_sanitize(item) for item in sorted(value, key=repr)]
    if isinstance(value, bytes):
        return {
            "encoding": "base64",
            "data": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _sanitize(value.value, key)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def sanitize(value: Any) -> Any:
    """Sanitize a value before it is written to an artifact."""

    return _sanitize(value)


def _last_sequence(descriptor: int) -> int:
    """Read the newest valid sequence without requiring a valid final line."""

    position = os.fstat(descriptor).st_size
    if position == 0:
        return 0
    remainder = b""
    while position:
        size = min(64 * 1024, position)
        position -= size
        remainder = os.pread(descriptor, size, position) + remainder
        lines = remainder.splitlines()
        if position and lines:
            remainder = lines.pop(0)
        else:
            remainder = b""
        for line in reversed(lines):
            try:
                value = json.loads(line)
                return max(0, int(value.get("sequence", 0))) if isinstance(value, dict) else 0
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                continue
    if remainder:
        try:
            value = json.loads(remainder)
            return max(0, int(value.get("sequence", 0))) if isinstance(value, dict) else 0
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return 0


def _discard_partial_tail(descriptor: int) -> None:
    """Discard an incomplete final JSONL record left by a terminated writer."""

    end = os.fstat(descriptor).st_size
    if end == 0 or os.pread(descriptor, 1, end - 1) == b"\n":
        return
    position = end - 1
    while position > 0:
        size = min(64 * 1024, position)
        position -= size
        newline = os.pread(descriptor, size, position).rfind(b"\n")
        if newline >= 0:
            os.ftruncate(descriptor, position + newline + 1)
            os.fsync(descriptor)
            return
    os.ftruncate(descriptor, 0)
    os.fsync(descriptor)


class EventLogger:
    """The host process's sole event-log writer."""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        agent_id: str | None = None,
        case_id: str | None = None,
        stage_id: str | None = None,
        context: Mapping[str, Any] | None = None,
        artifact_dir: Path | None = None,
        max_inline_bytes: int = 64 * 1024,
        spill_large_payloads: bool | None = None,
    ) -> None:
        if max_inline_bytes <= 0:
            raise ValueError("max_inline_bytes must be positive")
        self.path = path
        self.run_id = run_id
        self.agent_id = agent_id
        supplied_context = dict(context or {})
        supplied_context["run_id"] = run_id
        supplied_context["agent_id"] = agent_id
        if case_id is not None:
            supplied_context["case_id"] = case_id
        if stage_id is not None:
            supplied_context["stage_id"] = stage_id
        self.context = {
            key: _sanitize(supplied_context.get(key), key)
            for key in _CONTEXT_KEYS
        }
        self.context.update(
            {
                str(key): _sanitize(value, str(key))
                for key, value in supplied_context.items()
                if key not in _CONTEXT_KEYS
            }
        )
        self.artifact_dir = artifact_dir
        self.max_inline_bytes = max_inline_bytes
        self.spill_large_payloads = (
            artifact_dir is not None
            if spill_large_payloads is None
            else spill_large_payloads
        )
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        self._fd: int | None = os.open(path, flags, 0o600)
        try:
            _discard_partial_tail(self._fd)
            self._sequence = _last_sequence(self._fd)
            if artifact_dir is not None:
                artifact_dir.mkdir(parents=True, exist_ok=True)
                if artifact_dir.is_symlink():
                    raise ValueError(f"event artifact directory must not be a symbolic link: {artifact_dir}")
        except Exception:
            os.close(self._fd)
            self._fd = None
            raise

    def append(self, event: str, *, _spill_large: bool = False, **fields: Any) -> dict[str, Any]:
        # A lock keeps event sequence numbers and writes ordered.
        with self._lock:
            self._sequence += 1
            timestamp = datetime.now(UTC).isoformat()
            sanitized = {
                str(key): _sanitize(value, str(key))
                for key, value in fields.items()
            }
            event_context = dict(self.context)
            for key in _CONTEXT_KEYS:
                supplied = sanitized.pop(key, None)
                if event_context.get(key) is None and supplied is not None:
                    event_context[key] = supplied
            if (_spill_large or self.spill_large_payloads) and self.artifact_dir is not None:
                sanitized = {
                    key: self._externalize(value)
                    for key, value in sanitized.items()
                }
            record = {
                "schema_version": 2,
                "sequence": self._sequence,
                "ts": timestamp,
                "timestamp": timestamp,
                "event": event,
                "type": event,
                **event_context,
                **sanitized,
            }
            # The v2 envelope and bound identity are authoritative. Unbound
            # lifecycle fields may still be supplied for a run-level event.
            record.update(
                {
                    "schema_version": 2,
                    "sequence": self._sequence,
                    "ts": timestamp,
                    "timestamp": timestamp,
                    "event": event,
                    "type": event,
                    **{key: event_context.get(key) for key in _CONTEXT_KEYS},
                }
            )
            if self._fd is None:
                raise RuntimeError("event logger is closed")
            payload = (json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n").encode()
            remaining = memoryview(payload)
            while remaining:
                remaining = remaining[os.write(self._fd, remaining) :]
            os.fsync(self._fd)
            return record

    def _externalize(self, value: Any) -> Any:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) <= self.max_inline_bytes:
            return value
        assert self.artifact_dir is not None
        digest = hashlib.sha256(encoded).hexdigest()
        target = self.artifact_dir / f"sha256-{digest}.json"
        temporary_name = f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        directory_flags = os.O_RDONLY | os.O_CLOEXEC
        if hasattr(os, "O_DIRECTORY"):
            directory_flags |= os.O_DIRECTORY
        if hasattr(os, "O_NOFOLLOW"):
            directory_flags |= os.O_NOFOLLOW
        directory = os.open(self.artifact_dir, directory_flags)
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(temporary_name, flags, 0o600, dir_fd=directory)
            try:
                remaining = memoryview(encoded)
                while remaining:
                    remaining = remaining[os.write(descriptor, remaining) :]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            try:
                os.replace(
                    temporary_name,
                    target.name,
                    src_dir_fd=directory,
                    dst_dir_fd=directory,
                )
                os.fsync(directory)
            finally:
                try:
                    os.unlink(temporary_name, dir_fd=directory)
                except FileNotFoundError:
                    pass
        finally:
            os.close(directory)
        try:
            artifact = target.relative_to(self.path.parent).as_posix()
        except ValueError:
            artifact = str(target)
        return {
            "artifact": artifact,
            "sha256": digest,
            "bytes": len(encoded),
        }

    def read_all(self) -> list[dict[str, Any]]:
        with self._lock:
            descriptor = self._fd
            close_after_read = False
            if descriptor is None:
                flags = os.O_RDONLY | os.O_CLOEXEC
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                try:
                    descriptor = os.open(self.path, flags)
                except FileNotFoundError:
                    return []
                close_after_read = True
            try:
                content = os.pread(descriptor, os.fstat(descriptor).st_size, 0).decode()
            finally:
                if close_after_read:
                    os.close(descriptor)
        return [json.loads(line) for line in content.split("\n") if line]

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
