"""The RLM kernel sandbox: Landlock confines files, seccomp and Landlock remove the network."""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("ipykernel")
pytest.importorskip("jupyter_client")
pytest.importorskip("dill")
pytest.importorskip("jsonschema")

from RLM_Agent_Core import sandbox as sandbox_module  # noqa: E402
from RLM_Agent_Core.config import KernelConfig, ModelConfig, RLMConfig, RuntimeConfig  # noqa: E402
from RLM_Agent_Core.core import RLMCore  # noqa: E402
from RLM_Agent_Core.landlock_exec import landlock_abi  # noqa: E402
from RLM_Agent_Core.tools import RunContext, ToolRegistry, ToolSpec  # noqa: E402

pytestmark = pytest.mark.skipif(landlock_abi() < 1, reason="Landlock is unavailable on this kernel")

REPO = Path(__file__).resolve().parents[1]
PROMPTS = REPO / "src/RLM_Agent_Core/runtime_prompts"

PROBE = '''
import json, os, socket, subprocess, sys, tempfile
from pathlib import Path

def attempt(function):
    try:
        function()
        return True
    except BaseException:
        return False

Path("inside.txt").write_text("workspace-ok")
probe = {{
    "cwd": str(Path.cwd()),
    "home": os.environ.get("HOME"),
    "inside": Path("inside.txt").read_text(),
    "tempfile": attempt(lambda: tempfile.NamedTemporaryFile(dir=None).close()),
    "secret": attempt(lambda: Path({secret!r}).read_text()),
    "symlink": attempt(lambda: Path("outside-link/secret.txt").read_text()),
    "outside_write": attempt(lambda: Path({escaped!r}).write_text("escaped")),
    "repo": attempt(lambda: Path({repo!r}).read_text()),
    "passwd": attempt(lambda: Path("/etc/passwd").read_text()),
    "host_tmp_write": attempt(lambda: Path({host_tmp!r}).write_text("x")),
    "runtime_write": attempt(lambda: (Path(sys.prefix) / "pyvenv.cfg").write_text("blocked")),
    "child_cat": attempt(lambda: subprocess.run(["cat", {secret!r}], check=True, capture_output=True)),
    "signal_host": attempt(lambda: os.kill({host_pid}, 0)),
    "api_key_present": "ANTHROPIC_API_KEY" in os.environ,
    "tcp": attempt(lambda: socket.create_connection(("127.0.0.1", {port}), timeout=1).close()),
    "udp": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", {port}))),
    "ipv6": attempt(lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM).close()),
    "unix": attempt(lambda: socket.socket(socket.AF_UNIX).close()),
}}
print("__PROBE__" + json.dumps(probe, sort_keys=True))
'''


def _config(workspace: Path) -> RLMConfig:
    schema = workspace.parent / "schema.json"
    schema.write_text(json.dumps({"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object"}))
    return RLMConfig(
        ModelConfig("test/model", 100_000),
        RuntimeConfig(workspace, schema, prompt_directory=PROMPTS, kernel_python=Path(sys.executable)),
        KernelConfig(checkpoint_timeout_seconds=10, start_timeout_seconds=30),
        role="agent",
    )


def test_kernel_is_confined_to_its_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace, outside = tmp_path / "workspace", tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret, escaped = outside / "secret.txt", outside / "escaped.txt"
    secret.write_text("host-secret")
    (workspace / "outside-link").symlink_to(outside, target_is_directory=True)
    host_tmp = Path("/tmp") / f"rlm-sandbox-escape-{tmp_path.name}.txt"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-reach-kernel")
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    code = PROBE.format(secret=str(secret), escaped=str(escaped), repo=str(REPO / "pyproject.toml"),
                        host_tmp=str(host_tmp), host_pid=__import__("os").getpid(),
                        port=listener.getsockname()[1])
    core = RLMCore(_config(workspace))
    try:
        result = core.execute_cell(code, "probe")
        assert result.ok, result.output
        probe = json.loads(result.output.split("__PROBE__", 1)[1].splitlines()[0])
        core.execute_cell("kept = 41", "state-1")
        assert core.execute_cell("print(kept + 1)", "state-2").output.strip() == "42"
    finally:
        core.close()
        listener.close()

    assert probe["cwd"] == probe["home"] == str(workspace.resolve())
    assert probe["inside"] == "workspace-ok"
    assert probe["tempfile"] is True and probe["unix"] is True
    for name in ("secret", "symlink", "outside_write", "repo", "passwd", "host_tmp_write", "runtime_write",
                 "child_cat", "signal_host", "tcp", "udp", "ipv6"):
        assert probe[name] is False, name
    assert probe["api_key_present"] is False
    assert not escaped.exists() and not host_tmp.exists()


def test_kernel_reaches_host_tools_through_the_broker(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    calls: list[int] = []

    def double(value: int) -> int:
        calls.append(value)
        return 2 * value

    registry = ToolRegistry()
    registry.register(ToolSpec("double", double, "Double a number on the host.", roles=frozenset({"agent"})))
    core = RLMCore(_config(workspace), registry=registry, run_context=RunContext(role="agent"))
    try:
        result = core.execute_cell("print(await double(21))", "broker")
    finally:
        core.close()
    assert result.ok, result.output
    assert result.output.strip() == "42" and calls == [21]


def test_kernel_refuses_to_start_without_landlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(sandbox_module, "landlock_abi", lambda: 0)
    config = _config(workspace)
    with pytest.raises(sandbox_module.SandboxUnavailable, match="Landlock"):
        sandbox_module.kernel_argv(config.runtime, workspace / ".rlm_runtime/k", workspace / ".rlm_runtime/tmp")


def test_constrained_is_the_default_and_only_sandbox(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = _config(workspace)
    assert config.runtime.sandbox == "constrained"
    config.runtime.sandbox = "open"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="only supported sandbox"):
        config.runtime.validate()
