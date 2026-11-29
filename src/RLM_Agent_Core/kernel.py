"""Persistent IPython kernel with bounded per-cell execution."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from queue import Empty
from typing import Any

from .config import KernelConfig, RuntimeConfig
from .events import EventLogger
from .prompts import PromptStore
from .sandbox import WorkspacePathAlias, ensure_workspace_directory, kernel_argv


class CellState(StrEnum):
    SUCCESS = "success"
    PYTHON_ERROR = "python_error"
    TIMEOUT_INTERRUPTED = "timeout_interrupted"
    TIMEOUT_UNRESPONSIVE = "timeout_unresponsive"
    KERNEL_DIED = "kernel_died"
    PROTOCOL_ERROR = "protocol_error"


class RecoveryState(StrEnum):
    NOT_NEEDED = "not_needed"
    SAME_KERNEL = "same_kernel"
    CHECKPOINT_RESTORED = "checkpoint_restored"
    CHECKPOINT_PARTIALLY_RESTORED = "checkpoint_partially_restored"
    CLEAN_KERNEL = "clean_kernel"


@dataclass(slots=True)
class CellResult:
    state: CellState
    cell_id: str
    output: str = ""
    duration_seconds: float = 0.0
    execution_count: int | None = None
    error_name: str | None = None
    error_value: str | None = None
    recovery: RecoveryState = RecoveryState.NOT_NEEDED
    checkpoint_sequence: int | None = None
    # The model receives ``output``. Event logs use this untruncated value.
    full_output: str | None = None

    @property
    def ok(self) -> bool:
        return self.state == CellState.SUCCESS


@dataclass(slots=True)
class InterruptResult:
    responsive: bool
    duration_seconds: float
    error: str | None = None

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_MAX_IPC_PREFIX_BYTES = 90
_NAMESPACE_INVENTORY_MAX_VARIABLES = 800


class KernelSession:
    """One serialized Jupyter kernel that persists for an agent's lifetime."""

    def __init__(
        self,
        runtime: RuntimeConfig,
        config: KernelConfig,
        runtime_dir: Path,
        logger: EventLogger,
        prompts: PromptStore,
        *,
        bootstrap_code: str = "",
    ) -> None:
        self.runtime = runtime
        self.config = config
        self.runtime_dir = runtime_dir.absolute()
        self.logger = logger
        self.prompts = prompts
        self.bootstrap_code = bootstrap_code
        self._km: Any = None
        self._kc: Any = None
        self._lock = threading.Lock()
        self._generation = 0
        self._ipc_alias: WorkspacePathAlias | None = None

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def alive(self) -> bool:
        try:
            return bool(self._km and self._km.is_alive())
        except Exception:
            return False

    def start(self) -> None:
        from jupyter_client import KernelManager

        self.runtime.workspace.mkdir(parents=True, exist_ok=True)
        self.runtime_dir = ensure_workspace_directory(self.runtime.workspace, self.runtime_dir)
        sandbox_tmp = ensure_workspace_directory(
            self.runtime.workspace, self.runtime.workspace / ".rlm_runtime" / "tmp"
        )
        ipc_prefix = self.runtime_dir / "jupyter"
        if len(str(ipc_prefix).encode()) > _MAX_IPC_PREFIX_BYTES:
            self._ipc_alias = WorkspacePathAlias(self.runtime_dir, prefix="jupyter")
            assert self._ipc_alias.path is not None
            ipc_prefix = self._ipc_alias.path / "jupyter"
        connection_file = self.runtime_dir / f"kernel-{self._generation + 1}.json"
        manager_options: dict[str, Any] = {
            "connection_file": str(connection_file),
            "transport": "ipc",
            "ip": str(ipc_prefix),
        }
        manager = KernelManager(**manager_options)
        manager.kernel_spec.argv = kernel_argv(self.runtime, self.runtime_dir, sandbox_tmp)
        # The Landlock launcher execs the kernel in place; interrupts use the Jupyter
        # control channel.
        manager.kernel_spec.interrupt_mode = "message"
        env = os.environ.copy()
        env.update({"PYTHONNOUSERSITE": "1", "NO_COLOR": "1", "PYDEVD_DISABLE_FILE_VALIDATION": "1"})
        process_log_path = self.runtime_dir / f"kernel-{self._generation + 1}.log"
        try:
            with process_log_path.open("ab", buffering=0) as process_log:
                manager.start_kernel(
                    cwd=str(self.runtime.workspace),
                    env=env,
                    start_new_session=True,
                    stdout=process_log,
                    stderr=subprocess.STDOUT,
                )
                client = manager.client()
                client.start_channels()
                client.wait_for_ready(timeout=self.config.start_timeout_seconds)
        except Exception as exc:
            try:
                manager.shutdown_kernel(now=True)
            except Exception:
                pass
            self._cleanup_ipc_alias()
            detail = process_log_path.read_text(encoding="utf-8", errors="replace").strip()
            if detail:
                raise RuntimeError(f"{exc}\nkernel process log:\n{detail[-4_000:]}") from exc
            raise
        self._km, self._kc = manager, client
        self._generation += 1
        self.logger.append("kernel_started", generation=self._generation, sandbox=self.runtime.sandbox)
        setup = "import os\nos.environ['NO_COLOR']='1'\n%colors NoColor\n" + self.bootstrap_code
        result = self.execute(
            setup,
            f"bootstrap-{self._generation}",
            timeout=self.config.start_timeout_seconds,
            runtime_owned=True,
        )
        if not result.ok:
            self.shutdown(force=True)
            raise RuntimeError(f"kernel bootstrap failed: {result.output}")

    def execute(
        self,
        code: str,
        cell_id: str,
        *,
        timeout: float | None = None,
        runtime_owned: bool = False,
    ) -> CellResult:
        timeout = self.config.cell_timeout_seconds if timeout is None else timeout
        # One lock keeps notebook state changes in order.
        with self._lock:
            if not self.alive:
                return CellResult(
                    CellState.KERNEL_DIED,
                    cell_id,
                    output=self.prompts.load("runtime/kernel_not_running.txt"),
                )
            if not runtime_owned:
                # Tool calls are accepted only while this cell is active.
                marker = self._execute_raw(
                    f"_RLM_CURRENT_CELL_ID = {cell_id!r}",
                    f"activate-{cell_id}",
                    min(5.0, timeout),
                    allow_interrupt=False,
                )
                if not marker.ok:
                    return CellResult(
                        CellState.PROTOCOL_ERROR,
                        cell_id,
                        output=self.prompts.load("runtime/cell_activation_failed.txt"),
                    )
            result = self._execute_raw(code, cell_id, timeout, allow_interrupt=not runtime_owned)
            if not runtime_owned and self.alive:
                self._execute_raw("_RLM_CURRENT_CELL_ID = None", f"deactivate-{cell_id}", 2.0, allow_interrupt=False)
            return result

    def _execute_raw(self, code: str, cell_id: str, timeout: float, *, allow_interrupt: bool) -> CellResult:
        started = time.monotonic()
        outputs: list[str] = []
        error_name: str | None = None
        error_value: str | None = None
        execution_count: int | None = None
        try:
            msg_id = self._kc.execute(code, allow_stdin=False, stop_on_error=True)
            deadline = started + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Empty
                try:
                    message = self._kc.get_iopub_msg(timeout=min(remaining, 1.0))
                except Empty:
                    if not self.alive:
                        return CellResult(
                            CellState.KERNEL_DIED,
                            cell_id,
                            output=self.prompts.load("runtime/kernel_died.txt"),
                            duration_seconds=time.monotonic() - started,
                        )
                    if time.monotonic() < deadline:
                        continue
                    raise
                if message.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                content = message.get("content", {})
                message_type = message.get("msg_type") or message.get("header", {}).get("msg_type")
                if message_type == "stream":
                    outputs.append(str(content.get("text", "")))
                elif message_type in {"execute_result", "display_data"}:
                    text = content.get("data", {}).get("text/plain", "")
                    if text:
                        outputs.append(str(text) + "\n")
                    execution_count = content.get("execution_count", execution_count)
                elif message_type == "error":
                    error_name = content.get("ename")
                    error_value = content.get("evalue")
                    outputs.append(_ANSI_RE.sub("", "\n".join(content.get("traceback", []))) + "\n")
                elif message_type == "status" and content.get("execution_state") == "idle":
                    break
            self._drain_shell_reply(msg_id)
            state = CellState.PYTHON_ERROR if error_name else CellState.SUCCESS
            full_output = "".join(outputs)
            output = self._truncate(full_output)
            return CellResult(
                state,
                cell_id,
                output=output,
                duration_seconds=time.monotonic() - started,
                execution_count=execution_count,
                error_name=error_name,
                error_value=error_value,
                full_output=full_output,
            )
        except Empty:
            # First interrupt cleanly; restart only if the kernel stays stuck.
            interrupt = self.interrupt(cell_id)
            if not allow_interrupt:
                return CellResult(
                    CellState.PROTOCOL_ERROR if interrupt.responsive else CellState.TIMEOUT_UNRESPONSIVE,
                    cell_id,
                    output=(
                        f"Runtime-owned kernel operation exceeded {timeout:g} seconds and was interrupted."
                        if interrupt.responsive
                        else (
                            f"Runtime-owned kernel operation exceeded {timeout:g} seconds "
                            "and did not respond to interruption."
                        )
                    ),
                    duration_seconds=time.monotonic() - started,
                )
            state = CellState.TIMEOUT_INTERRUPTED if interrupt.responsive else CellState.TIMEOUT_UNRESPONSIVE
            return CellResult(
                state,
                cell_id,
                output=self.prompts.load(
                    "runtime/cell_timeout.txt" if interrupt.responsive else "runtime/cell_timeout_unresponsive.txt"
                ),
                duration_seconds=time.monotonic() - started,
                recovery=RecoveryState.SAME_KERNEL if interrupt.responsive else RecoveryState.NOT_NEEDED,
            )
        except Exception as exc:
            state = CellState.KERNEL_DIED if not self.alive else CellState.PROTOCOL_ERROR
            return CellResult(
                state,
                cell_id,
                output=f"{type(exc).__name__}: {exc}",
                duration_seconds=time.monotonic() - started,
            )

    def _drain_shell_reply(self, msg_id: str) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                reply = self._kc.get_shell_msg(timeout=max(0.01, deadline - time.monotonic()))
            except Empty:
                return
            if reply.get("parent_header", {}).get("msg_id") == msg_id:
                return

    def interrupt(self, cell_id: str = "") -> InterruptResult:
        started = time.monotonic()
        self.logger.append("kernel_interrupt_sent", cell_id=cell_id, generation=self._generation)
        try:
            self._km.interrupt_kernel()
            responsive = self._wait_for_idle(self.config.interrupt_grace_seconds)
            event = "kernel_interrupt_completed" if responsive else "kernel_interrupt_failed"
            self.logger.append(event, cell_id=cell_id, duration_seconds=time.monotonic() - started)
            return InterruptResult(responsive, time.monotonic() - started)
        except Exception as exc:
            self.logger.append("kernel_interrupt_failed", cell_id=cell_id, error=f"{type(exc).__name__}: {exc}")
            return InterruptResult(False, time.monotonic() - started, str(exc))

    def _wait_for_idle(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.alive:
                return False
            try:
                message = self._kc.get_iopub_msg(timeout=min(0.25, deadline - time.monotonic()))
            except Empty:
                continue
            if (
                (message.get("msg_type") or message.get("header", {}).get("msg_type")) == "status"
                and message.get("content", {}).get("execution_state") == "idle"
            ):
                return True
        return False

    def namespace_inventory(self) -> dict[str, str]:
        # Compaction needs names and types, not the full variable values.
        code = rf'''
import json as _rlm_json
_rlm_excluded = set(globals().get("_RLM_TOOL_PROXY_NAMES", set()))
_rlm_inventory_items = [
    (_name, type(_value).__module__ + "." + type(_value).__qualname__)
    for _name, _value in get_ipython().user_ns.items()
    if not _name.startswith("_")
    and _name not in _rlm_excluded
    and _name not in {{"In", "Out", "exit", "quit", "open", "get_ipython"}}
]
_rlm_inventory = dict(_rlm_inventory_items[-{_NAMESPACE_INVENTORY_MAX_VARIABLES}:])
print("__RLM_INVENTORY__" + _rlm_json.dumps(_rlm_inventory, sort_keys=True))
'''
        result = self.execute(code, "namespace-inventory", timeout=5.0, runtime_owned=True)
        marker = "__RLM_INVENTORY__"
        if not result.ok or marker not in result.output:
            return {}
        import json
        return json.loads(result.output.split(marker, 1)[1].splitlines()[0])

    def _truncate(self, output: str) -> str:
        cap = self.config.max_output_chars
        if len(output) <= cap:
            return output
        head = cap // 2
        tail = cap - head
        return f"{output[:head]}\n[... output truncated at {cap} characters ...]\n{output[-tail:]}"

    def shutdown(self, *, force: bool = False) -> None:
        manager, client = self._km, self._kc
        self._km = self._kc = None
        if client:
            try:
                client.stop_channels()
            except Exception:
                pass
        if manager:
            try:
                manager.shutdown_kernel(now=force)
            except Exception:
                self._kill_process_group(manager)
        self._cleanup_ipc_alias()
        self.logger.append("kernel_stopped", generation=self._generation, forced=force)

    def _cleanup_ipc_alias(self) -> None:
        if self._ipc_alias is not None:
            self._ipc_alias.cleanup()
            self._ipc_alias = None

    @staticmethod
    def _kill_process_group(manager: Any) -> None:
        try:
            process = manager.provisioner.process
            pid = process.pid
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except Exception:
            try:
                manager.shutdown_kernel(now=True)
            except Exception:
                pass
