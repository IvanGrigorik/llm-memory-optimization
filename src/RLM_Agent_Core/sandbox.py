"""Kernel interpreter selection and the mandatory Landlock boundary."""

from __future__ import annotations

import base64
import json
import os
import stat
import subprocess
import sys
import uuid
from pathlib import Path

from .config import RuntimeConfig
from .landlock_exec import landlock_abi

LAUNCHER = Path(__file__).with_name("landlock_exec.py")

# Only executable/runtime material is visible outside the agent workspace.
_SYSTEM_EXECUTABLE_DIRS = ("/bin", "/usr/bin", "/lib", "/lib64", "/usr/lib", "/usr/lib64")
_SYSTEM_READ_ONLY = (
    "/etc/ca-certificates",
    "/etc/hosts",
    "/etc/ld.so.cache",
    "/etc/localtime",
    "/etc/nsswitch.conf",
    "/etc/resolv.conf",
    "/etc/ssl",
    "/usr/share/ca-certificates",
    "/usr/share/locale",
    "/usr/share/zoneinfo",
    "/dev/random",
    "/dev/urandom",
    "/dev/zero",
)


class SandboxUnavailable(RuntimeError):
    pass


def _python_paths(python: Path) -> list[str]:
    """The interpreter, its standard library and the selected environment, all read-only."""
    env_root = python.parent.parent
    interpreter = python.resolve()
    base = interpreter.parent.parent
    return [str(env_root), str(interpreter), str(base / "lib"), str(base / "lib64")]


def selected_python(config: RuntimeConfig) -> Path:
    candidate = config.kernel_python or (
        Path(os.environ["RLM_KERNEL_PYTHON"]) if os.environ.get("RLM_KERNEL_PYTHON") else None
    )
    # Do not resolve the venv's Python symlink: its original path selects the venv.
    path = (candidate or Path(sys.executable)).absolute()
    if not path.exists():
        raise FileNotFoundError(f"kernel interpreter not found: {path}")
    return path


def ensure_workspace_directory(workspace: Path, path: Path) -> Path:
    """Create a real directory below workspace without following nested symlinks."""
    workspace = workspace.resolve(strict=True)
    path = path.absolute()
    try:
        relative = path.relative_to(workspace)
    except ValueError as exc:
        raise SandboxUnavailable(f"sandbox runtime path is outside its workspace: {path}") from exc
    # Walk each part without trusting nested symbolic links.
    current = workspace
    for part in relative.parts:
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            current.mkdir(mode=0o700)
            continue
        if not stat.S_ISDIR(mode):
            raise SandboxUnavailable(f"sandbox runtime path is not a real directory: {current}")
    return current


class WorkspacePathAlias:
    """Give one workspace directory a short /tmp path, for Unix socket path limits.

    The confined kernel sees the host's /tmp, so one symlink serves both sides. Landlock checks
    the resolved target, so the link grants no access outside the workspace.
    """

    def __init__(self, target: Path, *, prefix: str) -> None:
        self.target = target
        self.path: Path | None = None
        for _ in range(10):
            host_path = Path("/tmp") / f"rlm-{prefix}-{uuid.uuid4().hex[:12]}"
            try:
                host_path.symlink_to(target, target_is_directory=True)
            except FileExistsError:
                continue
            self.path = host_path
            break
        if self.path is None:
            raise RuntimeError("could not allocate a short workspace path alias")

    def cleanup(self) -> None:
        if self.path is not None:
            self.path.unlink(missing_ok=True)
            self.path = None


def kernel_argv(config: RuntimeConfig, runtime_dir: Path, sandbox_tmp: Path) -> list[str]:
    """Command that confines a new kernel with Landlock before it runs any agent code.

    Files: read-only system libraries, interpreter and kernel environment; read-write workspace;
    nothing else. Network: only Unix and route-netlink sockets (seccomp), and every TCP bind and
    connect is denied (Landlock, ABI 4 or newer).
    """
    python = selected_python(config)
    if landlock_abi() < 1:
        raise SandboxUnavailable("RLM kernels require Linux Landlock, which this kernel does not provide")
    workspace = config.workspace.resolve(strict=True)
    ensure_workspace_directory(workspace, runtime_dir)
    sandbox_tmp = ensure_workspace_directory(workspace, sandbox_tmp)
    env_root = python.parent.parent
    policy = {
        "paths": {
            "rx": [*_SYSTEM_EXECUTABLE_DIRS, *_python_paths(python)],
            "ro": list(_SYSTEM_READ_ONLY),
            "dev": ["/dev/null"],
            "rw": [str(workspace)],
        },
        "cwd": str(workspace),
        "parent_pid": os.getpid(),
        "env": {
            "HOME": str(workspace),
            "PATH": f"{python.parent}:/usr/bin:/bin",
            "VIRTUAL_ENV": str(env_root),
            "TMPDIR": str(sandbox_tmp),
            "TMP": str(sandbox_tmp),
            "TEMP": str(sandbox_tmp),
            "PYTHONNOUSERSITE": "1",
            "PYDEVD_DISABLE_FILE_VALIDATION": "1",
            "NO_COLOR": "1",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        },
    }
    encoded = base64.b64encode(json.dumps(policy, sort_keys=True).encode()).decode()
    return [
        str(python), "-I", str(LAUNCHER), encoded, "--",
        str(python), "-m", "ipykernel_launcher", "-f", "{connection_file}",
    ]


def environment_fingerprint(config: RuntimeConfig) -> dict[str, str]:
    python = selected_python(config)
    try:
        version = subprocess.check_output(
            [str(python), "-c", "import platform; print(platform.python_version())"],
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return {
        "kernel_environment": "ipython_kernel",
        "sandbox": config.sandbox,
        "sandbox_backend": "landlock",
        "python_executable": str(python),
        "python_version": version,
    }
