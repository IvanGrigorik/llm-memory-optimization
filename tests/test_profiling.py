from pathlib import Path

import pytest

from memopt import profiling


def test_long_csv_preserves_units_missing_values_and_locale():
    text = '''==PROF== Connected to process 12
"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"0","add_kernel","dram__bytes_read.sum","byte","1,234"
"0","add_kernel","dram__bytes_write.sum","byte","1.234,56"
"0","add_kernel","sm__warps_active.avg","%","N/A"
"0","add_kernel","bad__value.sum","byte","inf"
'''
    rows = profiling.parse_ncu_csv(text)
    assert [row["value"] for row in rows] == [1234, 1234.56, None, None]
    assert rows[0]["unit"] == "byte"
    assert rows[0]["invocation"] == "0"
    assert rows[2]["raw_value"] == "N/A"


def test_wide_csv_handles_unit_rows_and_repeated_headers():
    text = '''"ID","Kernel Name","dram__bytes_read.sum","lts__hit_rate.pct"
"","","byte","%"
"0","add_kernel","1,024","25.5"
"ID","Kernel Name","dram__bytes_read.sum","lts__hit_rate.pct"
"","","byte","%"
"1","other","4","NaN"
'''
    rows = profiling.parse_ncu_csv(text)
    assert len(rows) == 4
    assert rows[0]["value"] == 1024
    assert rows[1]["unit"] == "%"
    assert rows[-1]["value"] is None
    assert rows[-1]["kernel"] == "other"


class Harness:
    def __init__(self):
        self.invocations = 0

    def on_execute(self):
        self.invocations += 1

    def command(self, binary, mode, case, warmups=0, samples=1):
        return [binary, "--mode", mode, "--size", str(case["size"])]


def test_collect_has_exact_identity_and_persists_raw_reports(tmp_path, monkeypatch):
    executable = tmp_path / "example"
    executable.write_text("placeholder")
    harness = Harness()
    seen = []
    metric = "dram__bytes_read.sum"
    def run(argv, **kwargs):
        seen.append(argv)
        if "--query-metrics" in argv:
            return {"returncode": 0, "stdout": f"{metric} Counter\n", "stderr": ""}
        csv_path = Path(argv[argv.index("--log-file") + 1])
        csv_path.write_text('"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","add_kernel","dram__bytes_read.sum","byte","64"\n')
        return {"returncode": 0, "stdout": "", "stderr": "", "timed_out": False}
    monkeypatch.setattr(profiling, "run_command", run)
    monkeypatch.setattr(profiling.shutil, "which", lambda name: "/tools/ncu" if name == "ncu" else None)
    result = profiling.Profiler(harness, {"kernel_name": "add_kernel", "performance_cases": [{"id": "large", "size": 64}]}, {"profiling": {"metrics": [metric]}}).collect(str(executable), "hash123", tmp_path / "profile", context=True)
    assert result["source_hash"] == "hash123"
    assert result["metrics"][0]["value"] == 64
    command = seen[-1]
    assert command[command.index("--kernel-name") + 1] == "add_kernel"
    assert command[command.index("--launch-count") + 1] == "1"
    assert command[command.index("--kernel-name-base") + 1] == "function"
    assert harness.invocations == 1
    assert Path(result["artifacts"][0]["path"]).is_file()
    assert "SASS" not in " ".join(result["missing"])
    assert not (tmp_path / "profile/sass.txt").exists()
    assert "system context unavailable" in " ".join(result["missing"])
    assert seen[0][-1] == "--query-metrics"  # Base names only; no "--query-metrics-mode all".


def test_metrics_are_matched_by_base_name_and_report_ratios_and_launch_stats(tmp_path, monkeypatch):
    executable = tmp_path / "example"
    executable.write_text("placeholder")
    wanted = ["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
              "lts__t_sector_hit_rate.pct", "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
              "not_a__real_metric.sum"]
    selected = []

    def run(argv, **kwargs):
        if "--query-metrics" in argv:
            # The base-name listing has no rollup suffixes.
            names = ["l1tex__t_sectors_pipe_lsu_mem_global_op_ld", "l1tex__t_requests_pipe_lsu_mem_global_op_ld",
                     "lts__t_sector_hit_rate", "gpu__time_duration", "dram__bytes_read", "dram__bytes_write"]
            return {"returncode": 0, "stdout": "\n".join(f"{n}   Counter   byte   description" for n in names), "stderr": ""}
        selected.extend(argv[argv.index("--metrics") + 1].split(","))
        columns = ["ID", "Kernel Name", "launch__registers_per_thread", "launch__block_size", *wanted[:-1]]
        values = ["0", "add_kernel", "40", "256", "400", "100", "12.5", "1000", "3000", "1000"]
        Path(argv[argv.index("--log-file") + 1]).write_text(
            ",".join(f'"{c}"' for c in columns) + "\n" + ",".join(f'"{v}"' for v in values) + "\n")
        return {"returncode": 0, "stdout": "", "stderr": "", "timed_out": False}

    monkeypatch.setattr(profiling, "run_command", run)
    monkeypatch.setattr(profiling.shutil, "which", lambda name: "/tools/ncu" if name == "ncu" else None)
    result = profiling.Profiler(Harness(), {"kernel_name": "add_kernel", "performance_cases": [{"id": "large", "size": 64}]},
                                {"profiling": {"metrics": wanted}}).collect(str(executable), "hash", tmp_path / "profile")
    assert selected == wanted[:-1]
    assert result["missing"] == ["unsupported metric: not_a__real_metric.sum"]
    derived = {d["name"]: d["value"] for d in result["derived"]}
    assert derived == {"global_load_sectors_per_request": 4.0, "achieved_dram_bandwidth": 4.0}
    assert result["launch"] == {"launch__block_size": 256, "launch__registers_per_thread": 40}


def test_default_metrics_cover_the_catalog_groups():
    names = set(profiling.DEFAULT_METRICS)
    assert len(names) == len(profiling.DEFAULT_METRICS) == 37
    for metric in ("gpu__time_duration.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
                   "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum", "smsp__inst_executed_op_global_st.sum",
                   "lts__t_sector_hit_rate.pct", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
                   "smsp__warps_eligible.avg.per_cycle_active", "smsp__warp_issue_stalled_membar_per_warp_active.pct",
                   "l1tex__t_requests_pipe_lsu_mem_global_op_red.sum",
                   "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"):
        assert metric in names
    assert not any(name.startswith("launch__") for name in names)  # Launch stats come from the raw page.


def test_missing_profiler_is_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(profiling.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="ncu.*not on PATH"):
        profiling.Profiler(Harness(), {}, {}).collect("missing", "hash", tmp_path)


def test_empty_or_wrong_kernel_metrics_are_rejected(monkeypatch, tmp_path):
    binary = tmp_path / "kernel"
    binary.write_text("placeholder")
    metric = "dram__bytes_read.sum"
    monkeypatch.setattr(profiling.shutil, "which", lambda _: "/tools/ncu")
    def run(argv, **kwargs):
        if "--query-metrics" in argv:
            return {"returncode": 0, "stdout": metric, "stderr": ""}
        Path(argv[argv.index("--log-file") + 1]).write_text('"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","different_kernel","dram__bytes_read.sum","byte","64"\n')
        return {"returncode": 0, "stdout": "", "stderr": ""}
    monkeypatch.setattr(profiling, "run_command", run)
    with pytest.raises(RuntimeError, match="exact selected kernel"):
        profiling.Profiler(Harness(), {"kernel_name": "add_kernel", "performance_cases": [{"id": "case", "size": 1}]}, {"profiling": {"metrics": [metric]}}).collect(str(binary), "hash", tmp_path / "evidence")


def test_counter_permission_error_is_not_source_only_fallback(monkeypatch, tmp_path):
    binary = tmp_path / "kernel"
    binary.write_text("placeholder")
    metric = "dram__bytes_read.sum"
    monkeypatch.setattr(profiling.shutil, "which", lambda _: "/tools/ncu")
    def run(argv, **kwargs):
        if "--query-metrics" in argv:
            return {"returncode": 0, "stdout": metric, "stderr": ""}
        return {"returncode": 1, "stdout": "", "stderr": "ERR_NVGPUCTRPERM", "timed_out": False}
    monkeypatch.setattr(profiling, "run_command", run)
    with pytest.raises(RuntimeError, match="ERR_NVGPUCTRPERM"):
        profiling.Profiler(Harness(), {"kernel_name": "add_kernel", "performance_cases": [{"id": "case", "size": 1}]}, {"profiling": {"metrics": [metric]}}).collect(str(binary), "hash", tmp_path / "evidence")


def test_renamed_kernel_has_distinct_rejection_error(monkeypatch, tmp_path):
    binary = tmp_path / "kernel"
    binary.write_text("placeholder")
    monkeypatch.setattr(profiling.shutil, "which", lambda _: "/tools/ncu")
    def run(argv, **kwargs):
        if "--query-metrics" in argv:
            return {"returncode": 0, "stdout": "dram__bytes_read.sum", "stderr": ""}
        Path(argv[argv.index("--log-file") + 1]).write_text("==WARNING== No kernels were profiled.\nAvailable Kernels:\n1. renamed_kernel\n")
        return {"returncode": 0, "stdout": "", "stderr": ""}
    monkeypatch.setattr(profiling, "run_command", run)
    with pytest.raises(profiling.KernelNotProfiled, match="Preserve.*kernel_name"):
        profiling.Profiler(Harness(), {"kernel_name": "add_kernel", "performance_cases": [{"id": "case", "size": 1}]}, {}).collect(str(binary), "hash", tmp_path / "evidence")


@pytest.mark.parametrize("stats_succeeds", [True, False])
def test_nsys_context_is_exported_as_readable_evidence_or_missing_note(monkeypatch, tmp_path, stats_succeeds):
    binary = tmp_path / "kernel"
    binary.write_text("placeholder")
    metric = "dram__bytes_read.sum"
    seen = []
    harness = Harness()
    summary = '"Time (%)","Total Time (ns)","Instances","Name"\n"100","1200","1","add_kernel"\n'
    def run(argv, **kwargs):
        seen.append(argv)
        if "--query-metrics" in argv:
            return {"returncode": 0, "stdout": metric, "stderr": ""}
        if argv[:2] == ["/tools/nsys", "profile"]:
            Path(argv[argv.index("--output") + 1] + ".nsys-rep").write_bytes(b"binary-report")
        elif argv[:2] == ["/tools/nsys", "stats"]:
            return {"returncode": 0 if stats_succeeds else 1, "stdout": summary if stats_succeeds else "", "stderr": "" if stats_succeeds else "unsupported report", "timed_out": False}
        else:
            Path(argv[argv.index("--log-file") + 1]).write_text('"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","add_kernel","dram__bytes_read.sum","byte","64"\n')
        return {"returncode": 0, "stdout": "", "stderr": "", "timed_out": False}
    monkeypatch.setattr(profiling, "run_command", run)
    monkeypatch.setattr(profiling.shutil, "which", lambda name: f"/tools/{name}" if name in {"ncu", "nsys"} else None)
    result = profiling.Profiler(harness, {"kernel_name": "add_kernel", "performance_cases": [{"id": "case", "size": 1}]}, {"profiling": {"metrics": [metric]}}).collect(str(binary), "hash123", tmp_path / "evidence", context=True)
    raw = next(a for a in result["artifacts"] if a["kind"] == "systems")
    assert raw["binary_report"] is True
    assert Path(raw["path"]).read_bytes() == b"binary-report"
    stats_command = next(args for args in seen if args[1] == "stats")
    assert stats_command[stats_command.index("--report") + 1] == "cuda_gpu_kern_sum,cuda_api_sum"
    assert "--force-export=true" in stats_command
    assert harness.invocations == 2, "CPU stats export must not consume a GPU invocation"
    readable = [a for a in result["artifacts"] if a.get("origin") == "nsys" and not a.get("binary_report")]
    if stats_succeeds:
        assert len(readable) == 1
        assert readable[0]["kind"] == "profile"
        assert readable[0]["source_hash"] == "hash123"
        assert Path(readable[0]["path"]).read_text() == summary
    else:
        assert not readable
        assert "text export failed" in " ".join(result["missing"])
        assert "unsupported report" in (tmp_path / "evidence/nsys_stats.log").read_text()


def test_collect_records_device_limits_from_the_raw_page(tmp_path, monkeypatch):
    executable = tmp_path / "example"
    executable.write_text("placeholder")
    metric = "dram__bytes_read.sum"

    def run(argv, **kwargs):
        if "--query-metrics" in argv:
            return {"returncode": 0, "stdout": f"{metric} Counter\n", "stderr": ""}
        Path(argv[argv.index("--log-file") + 1]).write_text(
            '"ID","Kernel Name","device__attribute_display_name","device__attribute_multiprocessor_count",'
            '"device__attribute_max_shared_memory_per_multiprocessor","dram__bytes_read.sum"\n'
            '"","","","","byte","byte"\n'
            '"0","add_kernel","NVIDIA Fixture GPU","142","102400","64"\n')
        return {"returncode": 0, "stdout": "", "stderr": "", "timed_out": False}

    monkeypatch.setattr(profiling, "run_command", run)
    monkeypatch.setattr(profiling.shutil, "which", lambda name: "/tools/ncu" if name == "ncu" else None)
    result = profiling.Profiler(Harness(), {"kernel_name": "add_kernel", "performance_cases": [{"id": "large", "size": 64}]},
                                {"profiling": {"metrics": [metric]}}).collect(str(executable), "hash123", tmp_path / "profile")
    assert result["device"] == {"name": "NVIDIA Fixture GPU", "sm_count": 142, "shared_memory_per_sm_bytes": 102400}
    # Device attributes are context, not metrics an agent can cite as measurements.
    assert [m["name"] for m in result["metrics"]] == [metric]
