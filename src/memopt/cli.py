"""Command-line entry point; GPU work executes on the host running this process."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
import re
from pathlib import Path
import stat
import sys
import uuid

from .config import load_config
from .schemas import load_benchmark


# One GPU job per user and per visible GPU set, so jobs on different GPUs can run side by side.
GPU_LOCK_PATH = Path(f"/tmp/memopt-gpu-{os.getuid()}-"
                     f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'all').replace(',', '_').replace('/', '_')}.lock")


@contextmanager
def gpu_lock():
    descriptor = os.open(GPU_LOCK_PATH, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise RuntimeError("Unsafe GPU lock file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another memopt GPU job is running for this user; retry after it completes") from error
        yield
    finally:
        os.close(descriptor)


def _output(value: str | None, spec: dict | None = None, config: dict | None = None) -> Path:
    if value:
        return Path(value).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = lambda text: re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    benchmark = slug((spec or {}).get("id", "kernel"))
    model = slug((config or {}).get("model", {}).get("model_id", "model").rsplit("/", 1)[-1])
    return (Path("runs") / f"{stamp}_{benchmark}_{model}_{uuid.uuid4().hex[:4]}").resolve()


def _run_exit_status(path) -> int:
    from .artifacts import ArtifactStore
    state = ArtifactStore(Path(path)).state_path
    if not state.is_file():
        return 0
    return int(json.loads(state.read_text()).get("status") in {"failed", "stopped"})


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="memopt", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect GPU/tool availability without running kernels or models")
    doctor.add_argument("--config", help="YAML overrides merged over the packaged defaults")
    doctor.add_argument("--require-gpu", action="store_true", help="Exit with status 1 when required GPU tools are unavailable")
    for name in ("baseline", "optimize"):
        command = commands.add_parser(name)
        if name == "optimize":
            inputs = command.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--benchmark", help="Benchmark YAML manifest")
            inputs.add_argument("--resume", help="Resume an existing run with its frozen configuration")
            command.add_argument("--max-rounds", type=int,
                                 help="With --resume: raise the run's round limit, continuing a completed run")
        else:
            command.add_argument("--benchmark", required=True, help="Benchmark YAML manifest")
        command.add_argument("--config", help="YAML overrides merged over the packaged defaults")
        command.add_argument("--output", help="Run directory; default: runs/<timestamp>_<benchmark>_<model>_<id>")
        command.add_argument("--mode", choices=("source_only", "profiler_guided"))
        command.add_argument("--cuda-arch", help="CUDA compilation target, e.g. sm_80 or sm_89")
    report = commands.add_parser("report")
    report.add_argument("--run", required=True)
    learned = commands.add_parser("strategies", help="Ask a finished RLM run's agent which strategies its fastest "
                                                     "kernel uses (writes learned_strategies.json)")
    learned.add_argument("--run", required=True)
    viewer = commands.add_parser("serve", help="Open the read-only run explorer")
    viewer.add_argument("--runs", default="runs", help="Directory containing optimization runs")
    viewer.add_argument("--host", default="127.0.0.1")
    viewer.add_argument("--port", type=int, default=8765)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--config", required=True, help="Campaign YAML with benchmark/method/seed selection")
    return result


def _doctor(config: dict, require_gpu: bool) -> int:
    from .profiling import probe_environment

    diagnosis = probe_environment()
    required = ["nvcc"] + (["ncu"] if config["mode"] == "profiler_guided" else [])
    if config.get("sanitizer", "required") == "required":
        required.append("compute-sanitizer")
    missing = [name for name in required if not diagnosis.get("tools", {}).get(name, {}).get("available")
               or diagnosis["tools"][name].get("returncode") not in (None, 0)]
    if not diagnosis.get("gpus"):
        missing.append("CUDA GPU")
    diagnosis.update({"ready": not missing, "mode": config["mode"], "cuda_arch": config["cuda_arch"], "missing": missing})
    print(json.dumps(diagnosis, indent=2))
    return int(require_gpu and bool(missing))


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        if arguments.command == "doctor":
            return _doctor(load_config(arguments.config), arguments.require_gpu)
        if arguments.command == "serve":
            from .viewer import serve
            serve(Path(arguments.runs), arguments.host, arguments.port)
            return 0
        if arguments.command == "strategies":
            from . import loop
            print(loop.strategies(Path(arguments.run).resolve()))
            return 0
        if arguments.command == "report":
            from .evaluation import report

            print(report(Path(arguments.run).resolve()))
            return 0
        if arguments.command == "evaluate":
            from .evaluation import run_campaign

            with gpu_lock():
                print(run_campaign(Path(arguments.config).resolve()))
            return 0
        from . import loop

        if arguments.command == "optimize" and arguments.resume:
            if any((arguments.config, arguments.output, arguments.mode, arguments.cuda_arch)):
                raise ValueError("Resume uses the saved configuration; omit --config, --output and setting overrides")
            with gpu_lock():
                extra = {"max_rounds": arguments.max_rounds} if arguments.max_rounds is not None else {}
                run = loop.optimize(None, None, Path(arguments.resume).resolve(), resume=True, **extra)
                print(run)
            return _run_exit_status(run)
        if getattr(arguments, "max_rounds", None) is not None:
            raise ValueError("--max-rounds only applies with --resume; set limits.max_rounds in the config instead")
        overrides = {key: value for key, value in {
            "mode": arguments.mode, "cuda_arch": arguments.cuda_arch,
        }.items() if value is not None}
        config = load_config(arguments.config, overrides)
        spec = load_benchmark(arguments.benchmark)
        with gpu_lock():
            function = loop.baseline if arguments.command == "baseline" else loop.optimize
            run = function(spec, config, _output(arguments.output, spec, config))
            print(run)
        return _run_exit_status(run)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"memopt: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
