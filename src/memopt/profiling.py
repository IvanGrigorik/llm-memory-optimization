"""Collect source-bound Nsight evidence, separately from acceptance timing.

The metric selection follows the CudaForge profiler workflow (MIT, Zijian Zhang,
2025; upstream eaba693fa01bdafc9848334cada2d789e240ce3f). Collection and parsing
here are implemented for native executables; no upstream Python client is used.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any

from .harness import run_command


# Grouped by the strategy-catalog signatures they test. All names were checked
# against `ncu --query-metrics` (Nsight Compute 2026.1, RTX 6000 Ada).
DEFAULT_METRICS = [
    # Throughput: is the kernel memory-, compute- or latency-bound?
    "gpu__time_duration.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    # Coalescing: sectors per request and useful bytes per sector.
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
    # Vectorization: bytes per global load/store instruction.
    "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum",
    "smsp__inst_executed_op_global_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum",
    "smsp__inst_executed_op_global_st.sum",
    # Reuse: cache hit rates.
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    # Shared memory: bank conflicts and wavefronts per instruction.
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "smsp__inst_executed_op_shared_ld.sum",
    "smsp__inst_executed_op_shared_st.sum",
    # Latency: occupancy, eligible warps and the main stall reasons.
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_membar_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    # Atomics and reductions in global memory.
    "l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_red.sum",
    # Matrix kernels.
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    # Register spills, cp.async use and FP64 math (what SASS used to show).
    "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "smsp__inst_executed_op_ldgsts.sum",
    "smsp__sass_thread_inst_executed_op_fp64_pred_on.sum",
]

# Launch and occupancy statistics NCU always writes to its raw page.
LAUNCH_FIELDS = [
    "launch__grid_size", "launch__block_size", "launch__registers_per_thread",
    "launch__shared_mem_per_block_static", "launch__shared_mem_per_block_dynamic",
    "launch__waves_per_multiprocessor", "launch__occupancy_limit_blocks",
    "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
    "launch__occupancy_limit_warps", "sm__maximum_warps_per_active_cycle_pct",
]

# Ratios the catalog signatures use: (name, numerator, denominator, scale, unit).
DERIVED = [
    ("global_load_sectors_per_request", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
     "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", 1, "sectors"),
    ("global_store_sectors_per_request", "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
     "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum", 1, "sectors"),
    ("global_load_bytes_per_instruction", "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum",
     "smsp__inst_executed_op_global_ld.sum", 1, "byte"),
    ("global_store_bytes_per_instruction", "l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum",
     "smsp__inst_executed_op_global_st.sum", 1, "byte"),
    ("shared_load_wavefronts_per_instruction", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
     "smsp__inst_executed_op_shared_ld.sum", 1, ""),
    ("shared_store_wavefronts_per_instruction", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
     "smsp__inst_executed_op_shared_st.sum", 1, ""),
]


def derived_metrics(metrics: list[dict]) -> list[dict]:
    values = {m["name"]: m["value"] for m in metrics if m.get("value") is not None}
    result = []
    for name, numerator, denominator, scale, unit in DERIVED:
        if values.get(numerator) is not None and values.get(denominator):
            result.append({"name": name, "value": round(values[numerator] / values[denominator] * scale, 3),
                           "unit": unit, "formula": f"{numerator} / {denominator}"})
    duration = values.get("gpu__time_duration.sum")
    moved = (values.get("dram__bytes_read.sum") or 0) + (values.get("dram__bytes_write.sum") or 0)
    if duration and moved:
        # Bytes per nanosecond equals GB/s.
        result.append({"name": "achieved_dram_bandwidth", "value": round(moved / duration, 1), "unit": "GB/s",
                       "formula": "(dram__bytes_read.sum + dram__bytes_write.sum) / gpu__time_duration.sum"})
    return result


def base_name(metric: str) -> str:
    """NCU metric names are a base name plus rollup/submetric suffixes after the first dot."""
    return metric.split(".", 1)[0]


class KernelNotProfiled(RuntimeError):
    """A generated revision did not launch the benchmark's selected kernel."""


def _numeric(raw: str) -> float | None:
    value = raw.strip().replace("\u00a0", "").replace(" ", "").rstrip("%")
    if not value or value.lower() in {"n/a", "nan", "none", "notavailable", "-"}:
        return None
    if "," in value and "." in value:
        if value.rfind(",") > value.rfind("."):
            value = value.replace(".", "").replace(",", ".")
        else:
            value = value.replace(",", "")
    elif "," in value:
        if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", value):
            value = value.replace(",", "")
        else:
            value = value.replace(",", ".")
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except ValueError:
        return None


def parse_ncu_csv(text: str) -> list[dict[str, Any]]:
    """Normalize long or wide NCU CSV while retaining units and invocation IDs.

    Unavailable/nonfinite counters have ``value=None`` and retain ``raw_value``;
    they are never converted into zero. Preamble and repeated CSV headers are
    ignored. Wide metric exports may include an initial unit row.
    """
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    header: list[str] | None = None
    units: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    for row in rows:
        cleaned = [item.strip() for item in row]
        if "Kernel Name" in cleaned and ("Metric Name" in cleaned or "ID" in cleaned):
            header = cleaned
            units = {}
            continue
        if not header or not row or len(row) != len(header):
            continue
        data = dict(zip(header, row))
        kernel = data.get("Kernel Name", "").strip()
        if "Metric Name" in data:
            name = data["Metric Name"].strip()
            if not kernel or not name:
                continue
            entries = [(name, data.get("Metric Value", ""), data.get("Metric Unit", ""))]
        else:
            names = [name for name in header if "__" in name]
            if not kernel:
                if not data.get("ID", "").strip():
                    units = {name: data.get(name, "").strip() for name in names}
                continue
            entries = [(name, data.get(name, ""), units.get(name, "")) for name in names]
        for name, raw, unit in entries:
            records.append({
                "name": name,
                "value": _numeric(raw),
                "raw_value": raw,
                "unit": unit.strip(),
                "kernel": kernel,
                "invocation": data.get("ID", "").strip(),
                "process_id": data.get("Process ID", "").strip(),
            })
    return records


def probe_environment() -> dict[str, Any]:
    """Report executable availability/versions and device metadata, without kernels."""
    result: dict[str, Any] = {"tools": {}, "gpus": [], "errors": []}
    for name in ("nvcc", "ncu", "nsys", "compute-sanitizer", "nvidia-smi"):
        executable = shutil.which(name)
        item: dict[str, Any] = {"available": executable is not None, "path": executable}
        if executable:
            version = run_command([executable, "--version"], timeout=15)
            item["version"] = (version["stdout"] or version["stderr"]).strip()[:1500]
            item["returncode"] = version["returncode"]
        result["tools"][name] = item
    if result["tools"]["nvidia-smi"]["available"]:
        query = run_command([
            result["tools"]["nvidia-smi"]["path"],
            "--query-gpu=name,uuid,driver_version,compute_cap",
            "--format=csv,noheader",
        ], timeout=15)
        if query["returncode"] == 0:
            for row in csv.reader(io.StringIO(query["stdout"])):
                if len(row) == 4:
                    result["gpus"].append(dict(zip(
                        ("name", "uuid", "driver_version", "compute_capability"),
                        (item.strip() for item in row),
                    )))
        else:
            result["errors"].append(query["stderr"] or "GPU metadata query failed")
    return result


def _value(raw: str) -> float | str | None:
    """A metric value as a number when possible, else its text; None when NCU gave none."""
    text = raw.strip()
    if not text or text in {"-", "..."} or text.lower() in {"n/a", "nan"}:
        return None
    number = _numeric(text)
    return number if number is not None else text


def _rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text.lstrip("﻿"))))


def _raw_page(text: str, kernel: str) -> dict[str, dict]:
    """Every metric on NCU's raw page: {name: {"value", "unit"}}."""
    rows = _rows(text)
    start = next((i for i, row in enumerate(rows) if "Kernel Name" in row and "ID" in row), None)
    if start is None:
        raise RuntimeError("NCU raw page has no header row")
    header = rows[start]
    names = [(i, name) for i, name in enumerate(header) if "__" in name]
    units: dict[int, str] = {}
    for row in rows[start + 1:]:
        if len(row) != len(header):
            continue
        kernel_name = row[header.index("Kernel Name")].strip()
        if not kernel_name and not row[header.index("ID")].strip():
            units = {i: row[i].strip() for i, _ in names}
            continue
        # A templated kernel is listed as "void name<args>(params)"; keep only the function's own name.
        base = re.sub(r"<.*$", "", kernel_name.split("(", 1)[0]).split()
        if not base or base[-1] != kernel:
            continue
        metrics = {}
        for i, name in names:
            value = _value(row[i])
            if value is not None:
                metrics[name] = {"value": value, "unit": units.get(i, "")}
        return metrics
    raise KernelNotProfiled(f"NCU's raw page has no row for kernel '{kernel}'")


def _details_page(text: str) -> tuple[list[dict], list[dict]]:
    """NCU's section values and rule findings from the details page."""
    rows = _rows(text)
    start = next((i for i, row in enumerate(rows) if "Section Name" in row), None)
    if start is None:
        raise RuntimeError("NCU details page has no header row")
    header = rows[start]
    column = {name: header.index(name) for name in header}
    get = lambda row, name: row[column[name]].strip() if name in column and column[name] < len(row) else ""
    sections, rules = [], []
    # Metric rows stop after the metric columns; rule rows fill the rule columns.
    for row in rows[start + 1:]:
        if len(row) <= column["Section Name"]:
            continue
        if get(row, "Metric Name"):
            sections.append({"section": get(row, "Section Name"), "name": get(row, "Metric Name"),
                             "value": _value(get(row, "Metric Value")), "unit": get(row, "Metric Unit")})
        if get(row, "Rule Name"):
            rules.append({"section": get(row, "Section Name"), "rule": get(row, "Rule Name"),
                          "type": get(row, "Rule Type"), "description": get(row, "Rule Description"),
                          "estimated_speedup_type": get(row, "Estimated Speedup Type") or None,
                          "estimated_speedup": _value(get(row, "Estimated Speedup"))})
    return sections, rules


def _source_page(text: str) -> list[dict]:
    """Per CUDA source line: its counters and the SASS instructions compiled from it.

    Counters that are zero or absent are left out, so a missing counter means zero.
    """
    def counters(row, header, first):
        result = {}
        for name, raw in zip(header[first:], row[first:]):
            value = _value(raw)
            if value not in (None, 0, 0.0):
                result[name] = value
        return result

    lines: list[dict] = []
    file = function = None
    header: list[str] | None = None
    current: dict | None = None
    for row in _rows(text):
        if not row:
            continue
        if row[0] == "File Path":
            file, header, current = (row[1] if len(row) > 1 else None), None, None
        elif row[0] == "Function Name":
            function = row[1] if len(row) > 1 else None
        elif row[:2] == ["Line No", "Source"]:
            header = row
        elif header is not None and len(row) == len(header):
            line, code, address, instruction = row[0].strip(), row[1], row[2].strip(), row[3]
            if line:
                current = {"file": file, "function": function, "line": int(line) if line.isdigit() else line,
                           "code": code.strip(), "metrics": counters(row, header, 4), "sass": []}
                lines.append(current)
            elif address and address != "...":
                if current is None:
                    current = {"file": file, "function": function, "line": None, "code": "",
                               "metrics": {}, "sass": []}
                    lines.append(current)
                current["sass"].append({"address": address, "instruction": instruction.strip(),
                                        "metrics": counters(row, header, 4)})
    return [line for line in lines if line["metrics"] or line["sass"]]


def full_profile(raw: str, details: str, source: str, kernel: str) -> dict[str, Any]:
    sections, rules = _details_page(details)
    return {"metrics": _raw_page(raw, kernel), "sections": sections, "rules": rules, "source": _source_page(source)}


class Profiler:
    def __init__(self, harness: Any, spec: dict, config: dict):
        self.harness = harness
        self.spec = spec
        self.config = config
        self.settings = config.get("profiling", {})
        self.timeout = config.get("timeouts", {}).get("profile", 180)
        self._available_metrics: set[str] | None = None

    def _discover_metrics(self, ncu: str, output_dir: Path) -> set[str]:
        if self._available_metrics is not None:
            return self._available_metrics
        # Base names only: the "all" listing with every suffix exceeds the output capture limit.
        command = [ncu, "--query-metrics"]
        query = run_command(command, timeout=self.timeout)
        (output_dir / "metric_discovery.log").write_text(query["stdout"] + query["stderr"])
        if query["returncode"] != 0:
            raise RuntimeError("NCU metric discovery failed: " + (query["stderr"] or query["stdout"])[-2000:])
        if query.get("truncated"):
            raise RuntimeError("NCU metric discovery output was truncated; see metric_discovery.log")
        self._available_metrics = {base_name(name) for name in re.findall(r"\b[a-zA-Z0-9_]+__[a-zA-Z0-9_.]+", query["stdout"])}
        if not self._available_metrics:
            raise RuntimeError("NCU reported no available hardware metrics; see metric_discovery.log")
        return self._available_metrics

    def _launch(self, command: list[str], output_dir: Path, name: str) -> dict:
        callback = getattr(self.harness, "on_execute", None)
        if callback:
            callback()
        result = run_command(command, cwd=output_dir, timeout=self.timeout)
        (output_dir / f"{name}.log").write_text(result["stdout"] + result["stderr"])
        return result

    def collect_full(self, binary: str, source_hash: str, output_dir: Path, case: dict | None = None) -> Path:
        """Profile one invocation with NCU's full section set and source counters.

        Writes ``profile.json`` (every raw metric, section values, rule findings and per-line
        CUDA/SASS counters) next to the report and CSV exports, and returns its path.
        """
        ncu = shutil.which("ncu")
        if not ncu:
            raise RuntimeError("Nsight Compute (ncu) is not on PATH")
        binary_path = Path(binary).resolve()
        if not binary_path.is_file():
            raise RuntimeError(f"Cannot profile missing executable: {binary_path}")
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        case = case or self.spec["performance_cases"][0]
        kernel = self.spec.get("kernel_name", "")
        if not kernel or kernel.startswith("regex:"):
            raise RuntimeError("A literal kernel_name is required for exact invocation attribution")
        skip = int(self.spec.get("profile_launch_skip", 0))
        report = output_dir / "ncu_full.ncu-rep"
        app = self.harness.command(str(binary_path), "profile", case, warmups=0, samples=1)
        command = [
            ncu, "--set", "full", "--import-source", "yes",
            "--kernel-name-base", "function", "--kernel-name", kernel,
            "--launch-skip", str(skip), "--launch-count", "1", "--replay-mode", "kernel",
            "--cache-control", self.settings.get("cache_control", "all"),
            "--clock-control", self.settings.get("clock_control", "none"),
            "--export", str(report), "--force-overwrite", *app,
        ]
        profiled = self._launch(command, output_dir, "ncu_full_process")
        if profiled["returncode"] != 0 or profiled.get("timed_out") or not report.is_file():
            details = (profiled["stderr"] or profiled["stdout"])[-3000:]
            if "No kernels were profiled" in details:
                raise KernelNotProfiled(f"NCU did not observe the kernel '{kernel}'; keep the benchmark's kernel name")
            raise RuntimeError("NCU full profiling failed: " + details)
        pages = {}
        for page, extra in (("raw", ["--print-units", "base"]), ("details", []),
                            ("source", ["--print-source", "cuda,sass"])):
            path = output_dir / f"ncu_full_{page}.csv"
            # --log-file avoids the stdout capture limit for large exports.
            exported = run_command([ncu, "--import", str(report), "--csv", "--page", page, *extra,
                                    "--log-file", str(path)], cwd=output_dir, timeout=self.timeout)
            if exported["returncode"] != 0 or not path.is_file():
                raise RuntimeError(f"NCU {page} export failed: " + (exported["stderr"] or exported["stdout"])[-2000:])
            pages[page] = path.read_text(errors="replace")
        profile = {"source_hash": source_hash, "case": case.get("id"), "kernel": kernel,
                   **full_profile(pages["raw"], pages["details"], pages["source"], kernel)}
        destination = output_dir / "profile.json"
        destination.write_text(json.dumps(profile, indent=1, allow_nan=False))
        return destination

    def collect(
        self,
        binary: str,
        source_hash: str,
        output_dir: Path,
        case: dict | None = None,
        context: bool = False,
    ) -> dict[str, Any]:
        """Profile one declared invocation of the exact compiled source revision."""
        ncu = shutil.which("ncu")
        if not ncu:
            raise RuntimeError("Nsight Compute (ncu) is not on PATH; use a GPU allocation or explicitly select source_only mode")
        binary_path = Path(binary).resolve()
        if not binary_path.is_file():
            raise RuntimeError(f"Cannot profile missing executable: {binary_path}")
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        case = case or self.spec["performance_cases"][0]
        kernel = self.spec.get("kernel_name", "")
        if not kernel or kernel.startswith("regex:"):
            raise RuntimeError("A literal kernel_name is required for exact invocation attribution")
        available = self._discover_metrics(ncu, output_dir)
        requested = self.settings.get("metrics") or DEFAULT_METRICS
        selected = [metric for metric in requested if base_name(metric) in available]
        if not selected:
            raise RuntimeError("None of the requested NCU metrics are supported by the installed tool/GPU")
        missing = [f"unsupported metric: {metric}" for metric in requested if base_name(metric) not in available]
        skip = int(self.spec.get("profile_launch_skip", 0))
        if skip < 0:
            raise ValueError("profile_launch_skip must be nonnegative")
        csv_path = output_dir / "ncu.csv"
        report_path = output_dir / "ncu.ncu-rep"
        app = self.harness.command(str(binary_path), "profile", case, warmups=0, samples=1)
        command = [
            ncu, "--csv", "--page", "raw", "--print-units", "base",
            "--kernel-name-base", "function", "--print-kernel-base", "function",
            "--kernel-name", kernel, "--launch-skip", str(skip), "--launch-count", "1",
            "--replay-mode", "kernel", "--cache-control", self.settings.get("cache_control", "all"),
            "--clock-control", self.settings.get("clock_control", "none"),
            "--metrics", ",".join(selected), "--log-file", str(csv_path),
            "--export", str(report_path), "--force-overwrite", *app,
        ]
        meta = {
            "source_hash": source_hash, "binary": str(binary_path),
            "binary_sha256": hashlib.sha256(binary_path.read_bytes()).hexdigest(),
            "case_id": case.get("id"),
            "case": case, "kernel_name": kernel, "invocation_ordinal": skip + 1,
            "selected_metrics": selected, "command": command, "timing_source": "diagnosis_only",
            "replay_count": None,
        }
        (output_dir / "collection.json").write_text(json.dumps(meta, indent=2))
        profiled = self._launch(command, output_dir, "ncu_process")
        if profiled["returncode"] != 0 or profiled.get("timed_out"):
            details = profiled["stderr"] or profiled["stdout"]
            if csv_path.exists():
                details += "\n" + csv_path.read_text()
            raise RuntimeError("NCU profiling failed; check counter permissions/tool compatibility: " + details[-3000:])
        if not csv_path.is_file():
            raise RuntimeError("NCU completed without producing its raw metric CSV")
        records = parse_ncu_csv(csv_path.read_text())
        metrics = [record for record in records if record["kernel"] == kernel and record["name"] in selected]
        # NCU's raw page also reports device limits; keep them for agent context.
        from .context import DEVICE_ATTRIBUTES
        device = {}
        for record in records:
            name = DEVICE_ATTRIBUTES.get(record["name"])
            if record["kernel"] == kernel and name and name not in device:
                value = record["value"] if record["value"] is not None else record["raw_value"].strip()
                if value != "":
                    device[name] = value
        if not metrics and "No kernels were profiled" in csv_path.read_text():
            raise KernelNotProfiled(
                f"NCU did not observe the exact selected kernel '{kernel}'. "
                "Preserve the benchmark's kernel_name when editing the kernel and launch; inspect ncu.csv."
            )
        launch = {}
        for record in records:
            if record["kernel"] == kernel and record["name"] in LAUNCH_FIELDS and record["name"] not in launch:
                launch[record["name"]] = record["value"] if record["value"] is not None else record["raw_value"].strip()
        launch = {name: launch[name] for name in LAUNCH_FIELDS if name in launch}
        if not any(record["value"] is not None for record in metrics):
            raise RuntimeError("NCU produced no finite metrics for the exact selected kernel; inspect ncu.csv")
        invocation_ids = {record["invocation"] for record in metrics}
        if len(invocation_ids) != 1:
            raise RuntimeError("NCU output contains multiple invocations despite the single-launch selector")
        artifact_id = f"profile-{source_hash[:16]}-{case.get('id', 'case')}"
        artifacts = [{
            "id": artifact_id, "kind": "profile", "path": str(csv_path),
            "source_hash": source_hash, "case_id": case.get("id"),
            "kernel": kernel, "invocation": next(iter(invocation_ids)),
        }]
        if report_path.exists():
            artifacts.append({"id": artifact_id + "-report", "kind": "profile", "path": str(report_path), "source_hash": source_hash, "binary_report": True})
        for record in metrics:
            record["artifact_id"] = artifact_id
        for metric in selected:
            if not any(record["name"] == metric and record["value"] is not None for record in metrics):
                missing.append(f"unavailable value: {metric}")

        if context:
            nsys = shutil.which("nsys")
            if nsys:
                systems = self._launch([
                    nsys, "profile", "--trace=cuda,nvtx", "--sample=none",
                    "--force-overwrite=true", "--output", str(output_dir / "systems"), *app,
                ], output_dir, "nsys_process")
                reports = list(output_dir.glob("systems.nsys-rep"))
                if systems["returncode"] == 0 and reports:
                    systems_id = f"systems-{source_hash[:16]}"
                    artifacts.append({
                        "id": systems_id, "kind": "systems", "path": str(reports[0]),
                        "source_hash": source_hash, "binary_report": True, "origin": "nsys",
                    })
                    # Stats export is CPU post-processing, not another GPU run.
                    stats_command = [
                        nsys, "stats", "--report", "cuda_gpu_kern_sum,cuda_api_sum",
                        "--format", "csv", "--output", "-", "--force-export=true",
                        str(reports[0]),
                    ]
                    stats = run_command(stats_command, cwd=output_dir, timeout=self.timeout)
                    (output_dir / "nsys_stats.log").write_text(stats["stdout"] + stats["stderr"])
                    if stats["returncode"] == 0 and not stats.get("timed_out") and stats["stdout"].strip():
                        summary_path = output_dir / "systems_summary.txt"
                        summary_path.write_text(stats["stdout"])
                        artifacts.append({
                            "id": systems_id + "-summary", "kind": "profile", "origin": "nsys",
                            "path": str(summary_path), "source_hash": source_hash,
                            "case_id": case.get("id"), "reports": ["cuda_gpu_kern_sum", "cuda_api_sum"],
                            "raw_report_id": systems_id,
                        })
                    else:
                        missing.append("Nsight Systems text export failed or was empty; inspect nsys_stats.log")
                else:
                    missing.append("Nsight Systems collection failed; inspect nsys_process.log")
            else:
                missing.append("nsys not on PATH; system context unavailable")
        result = {**meta, "artifacts": artifacts, "metrics": metrics, "derived": derived_metrics(metrics),
                  "launch": launch, "missing": missing, "device": device}
        (output_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        return result
