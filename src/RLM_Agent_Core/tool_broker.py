"""Length-prefixed JSON tool broker over a private Unix-domain socket."""

from __future__ import annotations

import asyncio
import inspect
import json
import socket
import socketserver
import struct
import threading
import time
from enum import StrEnum
from pathlib import Path
from typing import Any

from .events import EventLogger
from .prompts import PromptStore
from .sandbox import WorkspacePathAlias
from .tools import RunContext, ToolRegistry, ToolSpec


class ToolState(StrEnum):
    SUCCESS = "success"
    INVALID_ARGUMENTS = "invalid_arguments"
    NOT_ALLOWED = "not_allowed"
    TOOL_ERROR = "tool_error"
    BROKER_ERROR = "broker_error"


_HEADER = struct.Struct("!I")
_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_MAX_UNIX_SOCKET_PATH_BYTES = 103


def _read_exact(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("broker connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket) -> dict[str, Any]:
    size = _HEADER.unpack(_read_exact(sock, _HEADER.size))[0]
    if size > _MAX_MESSAGE_BYTES:
        raise ValueError("broker message exceeds 16 MiB")
    value = json.loads(_read_exact(sock, size))
    if not isinstance(value, dict):
        raise ValueError("broker message must be a JSON object")
    return value


def send_message(sock: socket.socket, message: dict[str, Any]) -> None:
    payload = json.dumps(message, ensure_ascii=False, default=str).encode("utf-8")
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError("broker message exceeds 16 MiB")
    sock.sendall(_HEADER.pack(len(payload)) + payload)


class _ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        broker: ToolBroker = self.server.broker  # type: ignore[attr-defined]
        try:
            request = recv_message(self.request)
            response = broker.serve(request)
        except Exception as exc:
            response = {"state": ToolState.BROKER_ERROR, "error": f"{type(exc).__name__}: {exc}"}
        send_message(self.request, response)


class ToolBroker:
    def __init__(
        self,
        socket_path: Path,
        registry: ToolRegistry,
        run_context: RunContext,
        logger: EventLogger,
        prompts: PromptStore,
        *,
        concurrency: int = 8,
    ) -> None:
        self.requested_socket_path = socket_path
        self.socket_path = socket_path
        self.registry = registry
        self.run_context = run_context
        self.logger = logger
        self.prompts = prompts
        self._semaphore = threading.BoundedSemaphore(concurrency)
        self._active_cells: set[str] = set()
        self._cell_lock = threading.Lock()
        self._server: _ThreadingUnixServer | None = None
        self._thread: threading.Thread | None = None
        self._socket_alias: WorkspacePathAlias | None = None
        self._tools_enabled = True

    def start(self) -> None:
        if len(str(self.requested_socket_path).encode()) > _MAX_UNIX_SOCKET_PATH_BYTES:
            self._socket_alias = WorkspacePathAlias(self.requested_socket_path.parent, prefix="broker")
            assert self._socket_alias.path is not None
            self.socket_path = self._socket_alias.path / "broker.sock"
        else:
            self.socket_path = self.requested_socket_path
        try:
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            self.socket_path.unlink(missing_ok=True)
            self._server = _ThreadingUnixServer(str(self.socket_path), _Handler)
        except Exception:
            self.socket_path.unlink(missing_ok=True)
            if self._socket_alias is not None:
                self._socket_alias.cleanup()
                self._socket_alias = None
            raise
        self._server.broker = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._server.serve_forever, name="rlm-tool-broker", daemon=True)
        self._thread.start()
        self.logger.append("tool_broker_started", socket_path=str(self.socket_path))

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        if self._thread:
            self._thread.join(timeout=2)
        self.socket_path.unlink(missing_ok=True)
        if self._socket_alias is not None:
            self._socket_alias.cleanup()
            self._socket_alias = None
        self._server = None
        self._thread = None

    def activate_cell(self, cell_id: str) -> None:
        with self._cell_lock:
            self._active_cells.add(cell_id)

    def expire_cell(self, cell_id: str) -> None:
        with self._cell_lock:
            self._active_cells.discard(cell_id)

    def _is_active(self, cell_id: str) -> bool:
        with self._cell_lock:
            return cell_id in self._active_cells

    def allowed_specs(self) -> list[ToolSpec]:
        return self.registry.allowed_tools(self.run_context.role, self.run_context)

    def disable_tools(self, reason: str = "soft_turn_limit") -> None:
        """Refuse further host-tool calls while the agent finalizes its answer."""
        if self._tools_enabled:
            self._tools_enabled = False
            self.logger.append("host_tools_disabled", reason=reason)

    def serve(self, request: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        cell_id = str(request.get("cell_id", ""))
        call_id = str(request.get("tool_call_id", ""))
        name = str(request.get("tool", ""))
        arguments = request.get("arguments")
        state = ToolState.SUCCESS
        error: str | None = None
        result: Any = None

        self.logger.append(
            "tool.call",
            _spill_large=True,
            layer="host",
            cell_id=cell_id,
            tool_call_id=call_id,
            tool=name,
            arguments=arguments,
        )

        # Reject calls that do not belong to the active agent cell.
        if request.get("protocol") != 1:
            state, error = ToolState.BROKER_ERROR, "unsupported broker protocol"
        elif request.get("run_id") != self.logger.run_id or request.get("agent_id") != self.logger.agent_id:
            state, error = ToolState.BROKER_ERROR, "broker request identity does not match this agent"
        elif not self._is_active(cell_id):
            state, error = ToolState.BROKER_ERROR, "cell is no longer active"
        elif not isinstance(arguments, dict):
            state, error = ToolState.INVALID_ARGUMENTS, "tool arguments must be an object"
        else:
            spec = self.registry.get_allowed(name, self.run_context.role, self.run_context)
            if spec is None:
                state, error = ToolState.NOT_ALLOWED, f"tool {name!r} is not allowed for this role"
            elif not self._tools_enabled:
                result = {"error": self.prompts.load("runtime/host_tools_disabled_finalization.txt")}
            else:
                try:
                    # Bound parallel tool work across all active calls.
                    with self._semaphore:
                        result = spec.invoke(arguments, self.run_context)
                        if inspect.isawaitable(result):
                            result = asyncio.run(result)
                except TypeError as exc:
                    state, error = ToolState.INVALID_ARGUMENTS, str(exc)
                except Exception as exc:
                    state, error = ToolState.TOOL_ERROR, f"{type(exc).__name__}: {exc}"

        # Ignore late results after a cell timed out or finished.
        if state == ToolState.SUCCESS and not self._is_active(cell_id):
            state, error, result = ToolState.BROKER_ERROR, "tool result arrived after its cell expired", None
        response = {"state": state, "result": result, "error": error, "tool_call_id": call_id}
        self.logger.append(
            "host_tool_call",
            cell_id=cell_id,
            tool_call_id=call_id,
            tool=name,
            arguments=arguments,
            state=state,
            error=error,
            result_chars=len(json.dumps(result, default=str)) if result is not None else 0,
            duration_seconds=time.monotonic() - started,
        )
        self.logger.append(
            "tool.result",
            _spill_large=True,
            layer="host",
            cell_id=cell_id,
            tool_call_id=call_id,
            tool=name,
            state=state,
            error=error,
            result=result,
            duration_seconds=time.monotonic() - started,
        )
        return response

    def bootstrap_code(self) -> str:
        # Install small proxy functions inside the sandboxed kernel.
        definitions: list[str] = []
        for spec in self.allowed_specs():
            signature = spec.public_signature
            arg_names = [
                parameter.name
                for parameter in inspect.signature(spec.handler).parameters.values()
                if parameter.name != "run_context"
            ]
            argument_expr = "{" + ", ".join(f"{name!r}: {name}" for name in arg_names) + "}"
            definitions.append(
                f"async def {spec.name}{signature}:\n"
                f"    {spec.description!r}\n"
                f"    return await _rlm_broker_call({spec.name!r}, {argument_expr})\n"
                f"_RLM_TOOL_PROXY_NAMES.add({spec.name!r})\n"
            )
        bridge = _BRIDGE_BOOTSTRAP.replace("__RLM_SOCKET_PATH__", repr(str(self.socket_path)))
        bridge = bridge.replace("__RLM_RUN_ID__", repr(self.logger.run_id))
        bridge = bridge.replace("__RLM_AGENT_ID__", repr(self.logger.agent_id))
        bridge = bridge.replace(
            "__RLM_CONNECTION_CLOSED__", repr(self.prompts.load("runtime/broker_connection_closed.txt"))
        )
        bridge = bridge.replace(
            "__RLM_INACTIVE_CELL__", repr(self.prompts.load("runtime/broker_inactive_cell.txt"))
        )
        bridge = bridge.replace(
            "__RLM_BROKER_FAILURE__", repr(self.prompts.load("runtime/broker_failure.txt"))
        )
        return bridge + "\n\n".join(definitions)


_BRIDGE_BOOTSTRAP = r'''
import asyncio as _rlm_asyncio
import json as _rlm_json
import socket as _rlm_socket
import struct as _rlm_struct
import uuid as _rlm_uuid

_RLM_BROKER_SOCKET = __RLM_SOCKET_PATH__
_RLM_RUN_ID = __RLM_RUN_ID__
_RLM_AGENT_ID = __RLM_AGENT_ID__
_RLM_CURRENT_CELL_ID = None
_RLM_TOOL_PROXY_NAMES = set()

def _rlm_recv_exact(_sock, _count):
    _chunks = []
    while _count:
        _chunk = _sock.recv(_count)
        if not _chunk:
            raise RuntimeError(__RLM_CONNECTION_CLOSED__)
        _chunks.append(_chunk)
        _count -= len(_chunk)
    return b"".join(_chunks)

def _rlm_broker_roundtrip(_message):
    _payload = _rlm_json.dumps(_message).encode("utf-8")
    with _rlm_socket.socket(_rlm_socket.AF_UNIX, _rlm_socket.SOCK_STREAM) as _sock:
        _sock.connect(_RLM_BROKER_SOCKET)
        _sock.sendall(_rlm_struct.pack("!I", len(_payload)) + _payload)
        _size = _rlm_struct.unpack("!I", _rlm_recv_exact(_sock, 4))[0]
        return _rlm_json.loads(_rlm_recv_exact(_sock, _size))

async def _rlm_broker_call(_tool, _arguments):
    if not _RLM_CURRENT_CELL_ID:
        raise RuntimeError(__RLM_INACTIVE_CELL__)
    _response = await _rlm_asyncio.to_thread(_rlm_broker_roundtrip, {
        "protocol": 1,
        "run_id": _RLM_RUN_ID,
        "agent_id": _RLM_AGENT_ID,
        "cell_id": _RLM_CURRENT_CELL_ID,
        "tool_call_id": str(_rlm_uuid.uuid4()),
        "tool": _tool,
        "arguments": _arguments,
    })
    if _response.get("state") != "success":
        raise RuntimeError(_response.get("error") or __RLM_BROKER_FAILURE__)
    return _response.get("result")
'''
