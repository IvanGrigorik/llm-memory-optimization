"""Native executable adapter for trusted benchmark drivers and candidate CUDA code."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Callable


_ENV_ALLOW = {
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "TMPDIR",
    "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "CPLUS_INCLUDE_PATH",
    "CUDA_HOME", "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
    "CUDA_CACHE_PATH", "CUDA_CACHE_DISABLE", "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES", "OMP_NUM_THREADS",
}
_MAX_CAPTURE = 8 * 1024 * 1024


def process_environment(env: dict[str, str] | None = None) -> dict[str, str]:
    """Pass toolchain/device settings, without inheriting model/service credentials."""
    original = os.environ if env is None else env
    return {
        key: value for key, value in original.items()
        if (key in _ENV_ALLOW or key.startswith("LC_"))
        and not any(word in key.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH"))
    }


def run_command(
    argv: list[str], cwd: str | Path | None = None, timeout: float = 120,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run argv without a shell; bound time, capture size, and child-process lifetime."""
    if not argv or not all(isinstance(arg, str) for arg in argv):
        raise ValueError("Command must be a nonempty list of strings")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Command timeout must be positive and finite")
    started = time.monotonic()
    timed_out = False
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(
                argv, cwd=cwd, env=process_environment(env), stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, start_new_session=True,
            )
        except OSError as exc:
            return {
                "returncode": 127, "stdout": "", "stderr": str(exc),
                "timed_out": False, "elapsed_seconds": time.monotonic() - started,
                "command": argv, "truncated": False,
            }
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        stdout.seek(0)
        stderr.seek(0)
        out = stdout.read(_MAX_CAPTURE + 1)
        err = stderr.read(_MAX_CAPTURE + 1)
        truncated = len(out) > _MAX_CAPTURE or len(err) > _MAX_CAPTURE
        return {
            "returncode": process.returncode,
            "stdout": out[:_MAX_CAPTURE].decode("utf-8", errors="replace"),
            "stderr": err[:_MAX_CAPTURE].decode("utf-8", errors="replace"),
            "timed_out": timed_out, "elapsed_seconds": time.monotonic() - started,
            "command": argv, "truncated": truncated,
        }


def _payload(result: dict[str, Any]) -> dict[str, Any]:
    if result["timed_out"]:
        raise ValueError("Executable exceeded its timeout")
    if result["returncode"] != 0:
        raise ValueError(f"Executable exited {result['returncode']}: {result['stderr'][-4000:]}")
    if result.get("truncated"):
        raise ValueError("Executable output exceeded the capture limit")
    raw = result["stdout"].strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        # CUDA/toolchain diagnostics may precede a single-line result record.
        lines = [line for line in raw.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Executable produced no JSON result") from None
        try:
            value = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Executable result is not JSON: {exc}") from None
    if not isinstance(value, dict):
        raise ValueError("Executable result must be a JSON object")
    return value


def _compare(actual: Any, expected: Any, atol: float, rtol: float, location: str = "outputs") -> str | None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return f"{location}: output keys differ"
        for key in expected:
            mismatch = _compare(actual[key], expected[key], atol, rtol, f"{location}.{key}")
            if mismatch:
                return mismatch
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return f"{location}: output shape/length differs"
        for index, (a, b) in enumerate(zip(actual, expected)):
            mismatch = _compare(a, b, atol, rtol, f"{location}[{index}]")
            if mismatch:
                return mismatch
        return None
    if isinstance(expected, bool):
        return None if type(actual) is bool and actual == expected else f"{location}: boolean mismatch"
    if type(actual) not in (int, float) or type(expected) not in (int, float):
        return f"{location}: outputs must be numeric arrays/objects"
    if not math.isfinite(actual) or not math.isfinite(expected):
        return f"{location}: nonfinite output rejected"
    # Exact for integer outputs. A float output that happens to be whole prints like an integer, so a whole value
    # on one side only is still compared within the tolerance.
    if isinstance(expected, int) and isinstance(actual, int):
        return None if actual == expected else f"{location}: integer value mismatch ({actual} != {expected})"
    error = abs(actual - expected)
    allowance = atol + rtol * abs(expected)
    return None if error <= allowance else f"{location}: actual={actual}, reference={expected}, abs_error={error}, allowed={allowance}"


class Harness:
    """Compile, check and time the protocol declared by a benchmark manifest."""

    def __init__(self, spec: dict, config: dict, on_execute: Callable[[], None] | None = None):
        self.spec = spec
        self.config = config
        self.on_execute = on_execute

    def _timeout(self, name: str) -> float:
        return float(self.config.get("timeouts", {}).get(name, {"build": 120, "check": 30, "timing": 120}.get(name, 120)))

    def build(self, source_dir: Path, output_dir: Path) -> dict[str, Any]:
        source_dir = Path(source_dir).resolve()
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        binary = output_dir / "kernel"
        values = {"source_dir": str(source_dir), "binary": str(binary), "cuda_arch": str(self.config.get("cuda_arch", "sm_80"))}
        try:
            argv = [arg.format_map(values) for arg in self.spec["build"]]
            binary.unlink(missing_ok=True)
            result = run_command(argv, cwd=source_dir, timeout=self._timeout("build"))
        except (KeyError, ValueError) as exc:
            return {"status": "failed", "message": f"Invalid build declaration: {exc}"}
        passed = result["returncode"] == 0 and not result["timed_out"] and binary.is_file()
        return {
            **result, "status": "passed" if passed else "failed",
            "binary": str(binary) if passed else None,
            "message": "Build passed" if passed else ("Build timed out" if result["timed_out"] else result["stderr"][-8000:] or "Compiler did not produce an executable"),
        }

    def command(self, binary: str, mode: str, case: dict, warmups: int = 0, samples: int = 1) -> list[str]:
        values = {
            **case, "binary": str(Path(binary).resolve()), "mode": mode,
            "warmups": warmups, "samples": samples, "seed": case.get("seed", 0),
        }
        return [arg.format_map(values) for arg in self.spec["run"]]

    def _run(self, binary: str, mode: str, case: dict, warmups: int = 0, samples: int = 1) -> dict[str, Any]:
        argv = self.command(binary, mode, case, warmups, samples)
        if self.on_execute:
            self.on_execute()
        return run_command(
            argv, cwd=Path(binary).resolve().parent,
            timeout=self._timeout("check" if mode == "check" else "timing"),
        )

    def check(self, binary: str, reference_binary: str, cases: list[dict] | None = None) -> dict[str, Any]:
        cases = self.spec["correctness_cases"] if cases is None else cases
        if not cases:
            return {"status": "failed", "cases": [], "message": "No correctness cases were declared"}
        results = []
        for case in cases:
            record: dict[str, Any] = {"case": case}
            try:
                reference_run = self._run(reference_binary, "check", case)
                record["reference_process"] = reference_run
                reference = _payload(reference_run)
                if reference.get("correct", True) is not True:
                    raise ValueError("Immutable reference failed its independent check")
                if "outputs" not in reference:
                    raise ValueError("Reference result is missing outputs")
                candidate_run = self._run(binary, "check", case)
                record["candidate_process"] = candidate_run
                candidate = _payload(candidate_run)
                if candidate.get("correct", True) is not True:
                    # The driver's own scalar diagnostics (shape, wrong-output count, first wrong value) say what broke.
                    details = {key: value for key, value in candidate.items()
                               if key not in ("correct", "outputs", "distribution", "seed")
                               and isinstance(value, (int, float, str, bool))}  # never reveal how inputs are drawn
                    raise ValueError("Candidate failed its independent CPU/reference check"
                                     + (f" ({case.get('id', 'case')}: {json.dumps(details)[:400]})" if details else ""))
                if "outputs" not in candidate:
                    raise ValueError("Candidate result is missing outputs")
                mismatch = _compare(candidate["outputs"], reference["outputs"], float(self.spec.get("atol", 0)), float(self.spec.get("rtol", 0)))
                if mismatch:
                    raise ValueError(mismatch)
                record.update(status="passed", message="All observable outputs match the immutable reference")
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                record.update(status="failed", message=str(exc))
            results.append(record)
        passed = all(record["status"] == "passed" for record in results)
        failures = [record["message"] for record in results if record["status"] == "failed"]
        message = "Correctness passed" if passed else "; ".join(failures)
        hint = None if passed else self._crash_diagnosis(binary, results)
        if hint:
            message += "\n\n" + hint
        return {"status": "passed" if passed else "failed", "cases": results, "message": message,
                **({"crash_diagnosis": hint} if hint else {})}

    def _crash_diagnosis(self, binary: str, results: list[dict[str, Any]]) -> str | None:
        """When the candidate crashed, rerun its smallest crashed case under memcheck and return the first findings.

        A bare "illegal memory access" or "invalid argument" does not say which kernel, line or API call failed.
        """
        crashed = [r for r in results if r.get("candidate_process", {}).get("returncode") not in (0, None)]
        executable = shutil.which("compute-sanitizer")
        if not crashed or not executable:
            return None
        case = min(crashed, key=lambda r: r["case"].get("size", 0))["case"]
        argv = [executable, "--tool", "memcheck", "--print-limit", "3", "--show-backtrace", "device",
                *self.command(binary, "check", case)]
        if self.on_execute:
            self.on_execute()
        run = run_command(argv, cwd=Path(binary).resolve().parent, timeout=self._timeout("check"))
        skip = ("COMPUTE-SANITIZER", "Saved host backtrace", "Host Frame", "Target application returned")
        lines = [line.removeprefix("=========").strip() for line in (run["stdout"] + "\n" + run["stderr"]).splitlines()
                 if line.startswith("=========") and line.removeprefix("=========").strip()
                 and not any(word in line for word in skip)]
        if not lines:
            return None
        text = "\n".join(lines[:24])[:2500]
        return f"compute-sanitizer memcheck on case {case['id']} (first findings):\n{text}"

    def time(self, binary: str, case: dict, warmups: int, samples: int) -> dict[str, Any]:
        if samples < 1 or warmups < 0:
            return {"status": "failed", "samples_ms": [], "message": "Samples must be positive and warmups nonnegative"}
        result = self._run(binary, "time", case, warmups=warmups, samples=samples)
        try:
            payload = _payload(result)
            values = payload.get("samples_ms")
            if not isinstance(values, list) or len(values) != samples:
                raise ValueError("Driver must return exactly the requested number of samples_ms")
            if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError("All timing samples must be positive and finite")
            return {"status": "passed", "samples_ms": values, "case": case, "process": result, "message": "Timing completed"}
        except (ValueError, TypeError) as exc:
            return {"status": "failed", "samples_ms": [], "case": case, "process": result, "message": str(exc)}


def sanitize(harness: Harness, binary: str, config: dict) -> dict[str, Any]:
    """Run required memory/race/synchronization checks outside timing intervals.

    Memcheck covers every declared correctness shape. Racecheck and synccheck
    cover the final case, normally the largest boundary case. The controller
    decides whether an explicitly disabled check is acceptable for its run.
    """
    mode = config.get("sanitizer", "required")
    if mode == "off":
        return {"status": "skipped", "message": "Sanitizer explicitly disabled in configuration", "checks": []}
    if mode not in ("required", "memcheck"):
        return {"status": "failed", "message": "sanitizer must be required, memcheck or off", "checks": []}
    executable = shutil.which("compute-sanitizer")
    if not executable:
        return {"status": "failed", "message": "Required compute-sanitizer was not found on PATH", "checks": []}
    cases = harness.spec.get("correctness_cases", [])
    if not cases:
        return {"status": "failed", "message": "Sanitizer requires declared correctness cases", "checks": []}
    binary_path = Path(binary).resolve()
    selected = [("memcheck", case) for case in cases]
    if mode == "required":  # "memcheck": memory checks only, for a starting kernel that racecheck itself rejects.
        selected.extend((tool, cases[-1]) for tool in ("racecheck", "synccheck"))
    checks = []
    timeout = float(config.get("timeouts", {}).get("check", 30))
    for index, (tool, case) in enumerate(selected):
        log_path = binary_path.parent / f"sanitizer-{tool}-{index}.log"
        argv = [
            executable, "--tool", tool, "--error-exitcode", "99",
            "--log-file", str(log_path), *harness.command(str(binary_path), "check", case),
        ]
        if harness.on_execute:
            harness.on_execute()
        process = run_command(argv, cwd=binary_path.parent, timeout=timeout)
        record: dict[str, Any] = {"tool": tool, "case": case, "process": process, "log_path": str(log_path)}
        if log_path.is_file():
            with log_path.open(errors="replace") as handle:
                record["log"] = handle.read(1024 * 1024)
        passed = process["returncode"] == 0 and not process["timed_out"] and not process.get("truncated", False)
        message = f"{tool} passed"
        # The immutable driver's own check may expose a scheduling-dependent
        # mismatch under instrumentation even if the sanitizer reports no error.
        driver_failed = False
        for line in reversed(process["stdout"].splitlines()):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and payload.get("correct", True) is not True:
                driver_failed = True
                break
        if driver_failed:
            passed = False
            message = f"{tool}: driver correctness check failed under instrumentation"
        elif not passed:
            reason = "timed out" if process["timed_out"] else f"exited {process['returncode']}"
            if process.get("truncated"):
                reason = "exceeded the process output capture limit"
            message = f"{tool} {reason}: {process['stderr'][-4000:]}"
        record.update(status="passed" if passed else "failed", message=message)
        checks.append(record)
        if not passed:
            return {"status": "failed", "message": message, "checks": checks}
    return {"status": "passed", "message": "Required sanitizer checks passed", "checks": checks}
