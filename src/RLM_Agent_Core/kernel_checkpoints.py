"""Best-effort per-variable dill checkpoints with count-based retention."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

from .config import KernelConfig, RuntimeConfig
from .events import EventLogger
from .kernel import CellState, KernelSession, RecoveryState
from .prompts import PromptStore
from .sandbox import environment_fingerprint


@dataclass(slots=True)
class CheckpointResult:
    ok: bool
    sequence: int | None = None
    saved: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    path: str | None = None
    error: str | None = None
    kernel_unresponsive: bool = False


@dataclass(slots=True)
class RestoreResult:
    state: RecoveryState
    sequence: int | None = None
    restored: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    notice: str | None = None
    error: str | None = None


_CHECKPOINT_FORMAT = 1
_CREATE_MARKER = "__RLM_CHECKPOINT__"
_RESTORE_MARKER = "__RLM_RESTORE__"


class CheckpointManager:
    def __init__(
        self,
        directory: Path,
        kernel_config: KernelConfig,
        runtime_config: RuntimeConfig,
        logger: EventLogger,
        prompts: PromptStore,
        *,
        run_id: str,
        agent_id: str,
        excluded_names: set[str] | None = None,
    ) -> None:
        self.directory = directory
        self.kernel_config = kernel_config
        self.runtime_config = runtime_config
        self.logger = logger
        self.prompts = prompts
        self.run_id = run_id
        self.agent_id = agent_id
        self.excluded_names = excluded_names or set()
        directory.mkdir(parents=True, exist_ok=True)

    def _next_sequence(self) -> int:
        manifests = self._manifests()
        return (max((int(item["sequence"]) for item in manifests), default=0) + 1)

    def _manifests(self) -> list[dict[str, Any]]:
        manifests: list[dict[str, Any]] = []
        for path in self.directory.glob("checkpoint-*.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                value["manifest_path"] = str(path)
                manifests.append(value)
            except (OSError, ValueError, TypeError):
                continue
        return sorted(manifests, key=lambda item: int(item.get("sequence", -1)), reverse=True)

    def candidates(self) -> list[dict[str, Any]]:
        return self._manifests()[: self.kernel_config.checkpoint_keep_last]

    def latest_manifest(self) -> dict[str, Any] | None:
        values = self.candidates()
        return values[0] if values else None

    def create(self, kernel: KernelSession, source_cell_id: str) -> CheckpointResult:
        sequence = self._next_sequence()
        started = time.monotonic()
        temp_payload = self.directory / f".checkpoint-{sequence:06d}.{os.getpid()}.tmp"
        final_payload = self.directory / f"checkpoint-{sequence:06d}.dill"
        final_manifest = self.directory / f"checkpoint-{sequence:06d}.json"
        self.logger.append("kernel_checkpoint_started", checkpoint_sequence=sequence, cell_id=source_cell_id)
        # Serialization runs inside the kernel where the variables live.
        code = _CREATE_CODE.format(
            temp_payload=str(temp_payload),
            excluded=sorted(self.excluded_names),
            marker=_CREATE_MARKER,
        )
        result = kernel.execute(
            code,
            f"checkpoint-{sequence}",
            timeout=self.kernel_config.checkpoint_timeout_seconds,
            runtime_owned=True,
        )
        try:
            if not result.ok or _CREATE_MARKER not in result.output or not temp_payload.exists():
                raise RuntimeError(result.output or "checkpoint payload was not created")
            metadata = json.loads(result.output.split(_CREATE_MARKER, 1)[1].splitlines()[0])
            digest = _sha256_file(temp_payload)
            manifest = {
                "checkpoint_format": _CHECKPOINT_FORMAT,
                "sequence": sequence,
                "run_id": self.run_id,
                "agent_id": self.agent_id,
                "source_cell_id": source_cell_id,
                "created_at": datetime.now(UTC).isoformat(),
                **environment_fingerprint(self.runtime_config),
                "platform_python": platform.python_version(),
                "payload_file": final_payload.name,
                "payload_sha256": digest,
                "saved": metadata.get("saved", []),
                "saved_types": metadata.get("saved_types", {}),
                "skipped": metadata.get("skipped", {}),
                "serialization_seconds": time.monotonic() - started,
            }
            # Publish only complete payloads and manifests.
            os.replace(temp_payload, final_payload)
            _atomic_json(final_manifest, manifest)
            self.logger.append(
                "kernel_checkpoint_created",
                checkpoint_sequence=sequence,
                cell_id=source_cell_id,
                payload_sha256=digest,
                saved=manifest["saved"],
                skipped=manifest["skipped"],
                duration_seconds=time.monotonic() - started,
            )
            self._prune()
            return CheckpointResult(
                True,
                sequence=sequence,
                saved=list(manifest["saved"]),
                skipped=dict(manifest["skipped"]),
                path=str(final_manifest),
            )
        except Exception as exc:
            temp_payload.unlink(missing_ok=True)
            self.logger.append(
                "kernel_checkpoint_failed",
                checkpoint_sequence=sequence,
                cell_id=source_cell_id,
                error=f"{type(exc).__name__}: {exc}",
                duration_seconds=time.monotonic() - started,
            )
            return CheckpointResult(
                False,
                sequence=sequence,
                error=str(exc),
                kernel_unresponsive=result.state in {CellState.TIMEOUT_UNRESPONSIVE, CellState.KERNEL_DIED},
            )

    def _prune(self) -> None:
        for manifest in self._manifests()[self.kernel_config.checkpoint_keep_last :]:
            sequence = int(manifest["sequence"])
            manifest_path = Path(manifest["manifest_path"])
            payload_path = self.directory / str(manifest.get("payload_file", ""))
            manifest_path.unlink(missing_ok=True)
            payload_path.unlink(missing_ok=True)
            self.logger.append("kernel_checkpoint_pruned", checkpoint_sequence=sequence, reason="retention_count")

    def restore(self, kernel: KernelSession, manifest: dict[str, Any] | None = None, *, attempt: int = 1) -> RestoreResult:
        manifest = manifest or self.latest_manifest()
        if manifest is None:
            return RestoreResult(RecoveryState.CLEAN_KERNEL, error="no checkpoint available")
        sequence = int(manifest.get("sequence", -1))
        started = time.monotonic()
        self.logger.append("kernel_restore_attempted", checkpoint_sequence=sequence, attempt=attempt)
        try:
            # Restore only checkpoints made by the same environment.
            self._validate_manifest(manifest)
            payload_path = self.directory / str(manifest["payload_file"])
            code = _RESTORE_CODE.format(payload_path=str(payload_path), marker=_RESTORE_MARKER)
            cell = kernel.execute(
                code,
                f"restore-{sequence}",
                timeout=self.kernel_config.checkpoint_timeout_seconds,
                runtime_owned=True,
            )
            if not cell.ok or _RESTORE_MARKER not in cell.output:
                raise RuntimeError(cell.output or "restore operation returned no result")
            restored = json.loads(cell.output.split(_RESTORE_MARKER, 1)[1].splitlines()[0])
            names = list(restored.get("restored", []))
            failed = dict(restored.get("failed", {}))
            expected = list(manifest.get("saved", []))
            if expected and not names:
                raise RuntimeError("every variable in the checkpoint failed restoration")
            state = RecoveryState.CHECKPOINT_PARTIALLY_RESTORED if failed else RecoveryState.CHECKPOINT_RESTORED
            event = "kernel_restore_partially_completed" if failed else "kernel_restore_completed"
            self.logger.append(
                event,
                checkpoint_sequence=sequence,
                attempt=attempt,
                restored=names,
                failed=failed,
                duration_seconds=time.monotonic() - started,
            )
            notice = None
            if failed:
                notice = self.prompts.render(
                    "runtime/partial_checkpoint_restore.template.txt",
                    checkpoint_sequence=sequence,
                    failed_variables=", ".join(sorted(failed)),
                )
            return RestoreResult(state, sequence=sequence, restored=names, failed=failed, notice=notice)
        except Exception as exc:
            self.logger.append(
                "kernel_restore_failed",
                checkpoint_sequence=sequence,
                attempt=attempt,
                error=f"{type(exc).__name__}: {exc}",
                duration_seconds=time.monotonic() - started,
            )
            return RestoreResult(RecoveryState.CLEAN_KERNEL, sequence=sequence, error=str(exc))

    def _validate_manifest(self, manifest: dict[str, Any]) -> None:
        if manifest.get("checkpoint_format") != _CHECKPOINT_FORMAT:
            raise ValueError("incompatible checkpoint format")
        current = environment_fingerprint(self.runtime_config)
        for key in ("kernel_environment", "sandbox", "python_version"):
            if manifest.get(key) != current.get(key):
                raise ValueError(f"incompatible checkpoint {key}")
        payload = self.directory / str(manifest.get("payload_file", ""))
        if not payload.is_file():
            raise FileNotFoundError("checkpoint payload is missing")
        if _sha256_file(payload) != manifest.get("payload_sha256"):
            raise ValueError("checkpoint payload hash mismatch")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


# These scripts run inside the IPython kernel to save and restore its live variables.
_CREATE_CODE = r'''
import dill as _rlm_dill
import inspect as _rlm_inspect
import io as _rlm_io
import json as _rlm_json
import os as _rlm_os
import socket as _rlm_socket
import types as _rlm_types

_rlm_excluded = set({excluded!r}) | set(globals().get("_RLM_TOOL_PROXY_NAMES", set()))
_rlm_excluded |= {{"In", "Out", "exit", "quit", "open", "get_ipython"}}
_rlm_unsupported = (_rlm_types.ModuleType, _rlm_io.IOBase, _rlm_socket.socket)
_rlm_payload = {{}}
_rlm_saved_types = {{}}
_rlm_skipped = {{}}
for _rlm_name, _rlm_value in list(get_ipython().user_ns.items()):
    if _rlm_name.startswith("_") or _rlm_name in _rlm_excluded:
        continue
    try:
        if isinstance(_rlm_value, _rlm_unsupported):
            raise TypeError("unsupported live runtime object")
        if _rlm_inspect.isgenerator(_rlm_value) or _rlm_inspect.iscoroutine(_rlm_value) or _rlm_inspect.isasyncgen(_rlm_value):
            raise TypeError("unsupported generator or coroutine")
        _rlm_payload[_rlm_name] = _rlm_dill.dumps(_rlm_value)
        _rlm_saved_types[_rlm_name] = type(_rlm_value).__module__ + "." + type(_rlm_value).__qualname__
    except BaseException as _rlm_exc:
        _rlm_skipped[_rlm_name] = type(_rlm_exc).__name__ + ": " + str(_rlm_exc)
with open({temp_payload!r}, "wb") as _rlm_handle:
    _rlm_dill.dump(_rlm_payload, _rlm_handle)
    _rlm_handle.flush()
    _rlm_os.fsync(_rlm_handle.fileno())
print({marker!r} + _rlm_json.dumps({{
    "saved": sorted(_rlm_payload),
    "saved_types": _rlm_saved_types,
    "skipped": _rlm_skipped,
}}, sort_keys=True))
'''


_RESTORE_CODE = r'''
import dill as _rlm_dill
import json as _rlm_json
with open({payload_path!r}, "rb") as _rlm_handle:
    _rlm_payload = _rlm_dill.load(_rlm_handle)
_rlm_restored = []
_rlm_failed = {{}}
for _rlm_name, _rlm_bytes in _rlm_payload.items():
    try:
        get_ipython().user_ns[_rlm_name] = _rlm_dill.loads(_rlm_bytes)
        _rlm_restored.append(_rlm_name)
    except BaseException as _rlm_exc:
        _rlm_failed[_rlm_name] = type(_rlm_exc).__name__ + ": " + str(_rlm_exc)
print({marker!r} + _rlm_json.dumps({{"restored": sorted(_rlm_restored), "failed": _rlm_failed}}, sort_keys=True))
'''
