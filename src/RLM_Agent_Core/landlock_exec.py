"""Confine this process with Landlock and seccomp, then exec the kernel.

Run as ``python -I landlock_exec.py <policy> -- <program> <args...>``. ``<policy>`` is
base64-encoded JSON written by ``sandbox.kernel_argv``. The script uses only the standard
library because it runs with the kernel's interpreter before any sandboxed code.

Everything here fails closed: if a restriction cannot be applied, the kernel never starts.
Landlock and seccomp need no root. Both survive ``execve`` and are inherited by every child,
and neither can be loosened by the confined process.
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
import platform
import signal
import struct
import sys

# Landlock system calls use the same numbers on every architecture.
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1

# Filesystem rights (ABI version that introduced each right in parentheses).
EXECUTE = 1 << 0
WRITE_FILE = 1 << 1
READ_FILE = 1 << 2
READ_DIR = 1 << 3
REMOVE_DIR = 1 << 4
REMOVE_FILE = 1 << 5
MAKE_CHAR = 1 << 6
MAKE_DIR = 1 << 7
MAKE_REG = 1 << 8
MAKE_SOCK = 1 << 9
MAKE_FIFO = 1 << 10
MAKE_BLOCK = 1 << 11
MAKE_SYM = 1 << 12
REFER = 1 << 13  # (2)
TRUNCATE = 1 << 14  # (3)
IOCTL_DEV = 1 << 15  # (5)
_FILE_RIGHTS = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV

_NET_BIND_TCP, _NET_CONNECT_TCP = 1 << 0, 1 << 1  # (4)
_SCOPE_ABSTRACT_UNIX_SOCKET, _SCOPE_SIGNAL = 1 << 0, 1 << 1  # (6)

RIGHTS = {
    "rx": EXECUTE | READ_FILE | READ_DIR,
    "ro": READ_FILE | READ_DIR,
    "dev": READ_FILE | WRITE_FILE | TRUNCATE | IOCTL_DEV,
    "rw": -1,  # every handled right
}

_PR_SET_PDEATHSIG = 1
_PR_SET_SECCOMP = 22
_PR_SET_NO_NEW_PRIVS = 38
_SECCOMP_MODE_FILTER = 2

# seccomp: (audit architecture, socket, io_uring_setup, io_uring_enter, io_uring_register).
_SECCOMP_ARCH = {
    "x86_64": (0xC000003E, 41, 425, 426, 427),
    "aarch64": (0xC00000B7, 198, 425, 426, 427),
}
_AF_UNIX = 1
# ZeroMQ calls getifaddrs(), which needs a read-only NETLINK_ROUTE socket, and aborts the
# kernel if that fails. Route netlink cannot send traffic or change interfaces without
# CAP_NET_ADMIN, so it is the only other socket family allowed.
_AF_NETLINK, _NETLINK_ROUTE = 16, 0
_EACCES = 13

_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long
_libc.prctl.restype = ctypes.c_int


class SandboxError(RuntimeError):
    pass


def _check(result: int, what: str) -> int:
    if result < 0:
        error = ctypes.get_errno()
        raise SandboxError(f"{what} failed: {os.strerror(error)} (errno {error})")
    return result


def landlock_abi() -> int:
    """Return the kernel's Landlock ABI version, or 0 if Landlock is unavailable."""
    version = _libc.syscall(_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(_CREATE_RULESET_VERSION))
    return int(version) if version > 0 else 0


def _handled_fs(abi: int) -> int:
    rights = (MAKE_SYM << 1) - 1
    if abi >= 2:
        rights |= REFER
    if abi >= 3:
        rights |= TRUNCATE
    if abi >= 5:
        rights |= IOCTL_DEV
    return rights


def _apply_landlock(policy: dict, abi: int) -> None:
    handled_fs = _handled_fs(abi)
    handled_net = _NET_BIND_TCP | _NET_CONNECT_TCP if abi >= 4 else 0
    scoped = _SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL if abi >= 6 else 0
    attr = ctypes.create_string_buffer(struct.pack("=QQQ", handled_fs, handled_net, scoped))
    ruleset = _check(
        _libc.syscall(_CREATE_RULESET, attr, ctypes.c_size_t(len(attr.raw)), ctypes.c_uint32(0)),
        "landlock_create_ruleset",
    )
    try:
        for kind, paths in policy["paths"].items():
            wanted = handled_fs if RIGHTS[kind] == -1 else RIGHTS[kind] & handled_fs
            for path in paths:
                try:
                    fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except FileNotFoundError:
                    continue
                try:
                    rights = wanted if os.path.isdir(path) else wanted & _FILE_RIGHTS
                    rule = ctypes.create_string_buffer(struct.pack("=Qi", rights, fd))
                    _check(
                        _libc.syscall(_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH),
                                      rule, ctypes.c_uint32(0)),
                        f"landlock_add_rule({path})",
                    )
                finally:
                    os.close(fd)
        # No network rules: with TCP handled, every bind and connect is denied.
        _check(_libc.syscall(_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)), "landlock_restrict_self")
    finally:
        os.close(ruleset)


def _bpf(code: int, k: int, jt: int = 0, jf: int = 0) -> bytes:
    return struct.pack("=HBBI", code, jt, jf, k)


def _apply_seccomp() -> None:
    """Allow only Unix and route-netlink sockets and no io_uring, so no IP socket (TCP, UDP, raw)
    can exist."""
    machine = platform.machine()
    if machine not in _SECCOMP_ARCH:
        raise SandboxError(f"no seccomp filter for architecture {machine!r}; refusing to start a networked kernel")
    arch, socket_nr, *uring = _SECCOMP_ARCH[machine]
    ld, jeq, jge, ret = 0x20, 0x15, 0x35, 0x06
    allow, deny, kill = 0x7FFF0000, 0x00050000 | _EACCES, 0x80000000
    program = [
        _bpf(ld, 4),  # seccomp_data.arch
        _bpf(jeq, arch, 1, 0),
        _bpf(ret, kill),  # other ABIs (for example 32-bit x86) are not allowed at all
        _bpf(ld, 0),  # seccomp_data.nr
    ]
    if machine == "x86_64":
        program += [_bpf(jge, 0x40000000, 0, 1), _bpf(ret, deny)]  # x32 system calls
    for number in uring:
        program += [_bpf(jeq, number, 0, 1), _bpf(ret, deny)]
    program += [
        _bpf(jeq, socket_nr, 0, 6),
        _bpf(ld, 16),  # low 32 bits of args[0], the address family
        _bpf(jeq, _AF_UNIX, 4, 0),
        _bpf(jeq, _AF_NETLINK, 0, 2),
        _bpf(ld, 32),  # low 32 bits of args[2], the protocol
        _bpf(jeq, _NETLINK_ROUTE, 1, 0),
        _bpf(ret, deny),
        _bpf(ret, allow),
    ]
    filters = ctypes.create_string_buffer(b"".join(program))
    # struct sock_fprog {unsigned short len; struct sock_filter *filter;} with native alignment.
    fprog = ctypes.create_string_buffer(struct.pack("@HP", len(program), ctypes.addressof(filters)))
    _check(_libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, fprog, 0, 0), "seccomp filter")


def confine(policy: dict) -> None:
    abi = landlock_abi()
    if abi < 1:
        raise SandboxError("Landlock is unavailable; refusing to start an unconfined kernel")
    # Exit with the controlling process so no orphaned kernel outlives the run.
    _check(_libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0), "PR_SET_PDEATHSIG")
    if os.getppid() != policy["parent_pid"]:
        raise SandboxError("the controlling process exited before the kernel started")
    _check(_libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "PR_SET_NO_NEW_PRIVS")
    _apply_seccomp()
    _apply_landlock(policy, abi)


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[2] != "--":
        print("usage: landlock_exec.py <policy> -- <program> [args...]", file=sys.stderr)
        return 2
    policy = json.loads(base64.b64decode(argv[1]))
    try:
        confine(policy)
        os.chdir(policy["cwd"])
        os.execve(argv[3], argv[3:], policy["env"])
    except (SandboxError, OSError) as exc:
        print(f"sandbox: {exc}", file=sys.stderr)
        return 126
    return 0  # unreachable: execve replaced this process


if __name__ == "__main__":
    sys.exit(main(sys.argv))
