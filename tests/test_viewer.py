"""Local Python run explorer and artifact access boundaries."""
import json
from pathlib import Path

import pytest

from memopt.artifacts import write_json
from memopt.viewer import RunLibrary, serve


@pytest.fixture
def library(tmp_path):
    runs = tmp_path / "runs"
    run = runs / "sample-run"
    rounds = [{"round": 0, "name": "round_00_baseline", "correct": True, "speedup_vs_baseline": 1.0}]
    for number, name, correct, speed in [(1, "round_01_uncoalesced-access", True, 2.5),
                                         (2, "round_02_bank-conflicts", False, None)]:
        rounds.append({"round": number, "name": name, "correct": correct, "speedup_vs_baseline": speed})
    write_json(run / "internal/checkpoint.json", {
        "status": "complete", "reason": "Completed all 2 optimization rounds", "round": 2,
        "baseline_ready": True, "config": {"mode": "source_only",
            "model": {"model_id": "test/model", "reasoning_effort": "high"}, "limits": {"max_rounds": 2}},
        "spec": {"id": "fixture", "editable_paths": ["kernel.cuh"]}, "rounds": rounds, "best": 1,
        "usage": {"reasoning_tokens": None}})
    for entry in rounds:
        directory = run / "rounds" / entry["name"]
        (directory / "kernel").mkdir(parents=True)
        (directory / "kernel/kernel.cuh").write_text(f"// kernel of round {entry['round']}\n")
        (directory / "summary.md").write_text("Summary\n")
        performance = {"ms": 2.0, "baseline_ms": 5.0, "speedup_vs_baseline": entry["speedup_vs_baseline"]} if entry["correct"] else None
        write_json(directory / "results.json", {"correct": entry["correct"], "performance": performance,
                                                "base_round": None if entry["round"] == 0 else 0})
        if entry["round"]:
            work = run / "internal/rounds" / f"round_{entry['round']:02d}"
            write_json(work / "attempt-1/check.json", {"correct": entry["correct"]})
            write_json(work / "finder_trace.json", {"output": {"base_round": 0, "strategies": ["Bank conflicts"]}, "steps": [{
                "step_number": 1, "observations": "Exact saved tool output <script>alert(1)</script>",
                "tool_calls": [{"id": "test-call", "function": {"name": "read_kernel", "arguments": {"round": 0}}}],
                "model_input_messages": [{"role": "system", "content": "Actual system prompt"},
                                         {"role": "user", "content": "Actual input prompt"}]}]})
    (run / ".env").write_text("DEEPINFRA_API_KEY=must-not-be-served")
    return RunLibrary(runs)


def test_details_list_round_folders_traces_and_attempts(library):
    index = library.index()
    run = index["runs"][0]
    assert run["rounds"] == run["completed_rounds"] == 2
    assert run["speedup"] == 2.5 and run["best"] == "round_01_uncoalesced-access" and run["correct"] == 1
    detail = library.detail("sample-run")
    assert [r["name"] for r in detail["rounds"]] == ["round_00_baseline", "round_01_uncoalesced-access", "round_02_bank-conflicts"]
    first = detail["rounds"][1]
    assert first["traces"] == {"finder": "internal/rounds/round_01/finder_trace.json"}
    assert first["attempts"] == [{"number": 1, "path": "internal/rounds/round_01/attempt-1", "checked": True,
                                  "correct": True, "correctness": {}}]
    assert not first["in_progress"]
    assert first["results"]["performance"]["speedup_vs_baseline"] == 2.5
    assert detail["rounds"][2]["results"]["correct"] is False
    assert detail["best"] == 1
    assert detail["summary"]["reasoning_effort"] == "high"
    paths = {f["path"] for f in detail["files"]}
    assert "rounds/round_00_baseline/kernel/kernel.cuh" in paths
    assert ".env" not in paths


def test_a_round_still_running_is_listed_with_its_attempts(library):
    work = library.root / "sample-run/internal/rounds/round_03"
    write_json(work / "finder_trace.json", {"output": {"base_round": 1, "strategies": ["Missing reuse"]}})
    write_json(work / "attempt-1/check.json", {"correct": False, "correctness": {"build": "failed", "error": "expected ';'"}})
    (work / "attempt-2").mkdir()
    running = library.detail("sample-run")["rounds"][-1]
    assert running["number"] == 3 and running["in_progress"] and running["path"] is None
    assert running["results"] == {"base_round": 1, "strategies": ["Missing reuse"]}
    assert [(a["number"], a["checked"], a["correct"]) for a in running["attempts"]] == [(1, True, False), (2, False, None)]


def test_older_layouts_are_listed_as_files_only(tmp_path):
    run = tmp_path / "old-run"
    write_json(run / "internal/checkpoint.json", {"status": "complete", "history": [], "current": {"id": "original"},
                                                  "spec": {"id": "old"}, "config": {}})
    write_json(run / "rounds/round-01/outcome.json", {"accepted": False})
    detail = RunLibrary(tmp_path).detail("old-run")
    assert detail["summary"]["layout"] == "legacy" and detail["rounds"] == []
    assert any(f["path"] == "rounds/round-01/outcome.json" for f in detail["files"])


@pytest.mark.parametrize("name,path", [
    ("..", "anything.json"), ("/tmp", "anything.json"), ("sample-run", "../../secret.json"),
    ("sample-run", ".env"), ("sample-run", "/etc/passwd"), ("sample-run", "internal/../.env"),
    ("sample-run", "internal\\checkpoint.json"),
])
def test_artifact_access_cannot_escape_or_read_secrets(library, name, path):
    with pytest.raises((ValueError, FileNotFoundError)):
        library.file(name, path)


def test_symlinks_cannot_expose_outside_files(library, tmp_path):
    outside = tmp_path / "secret.json"
    outside.write_text('{"secret": true}')
    (library.root / "sample-run/leak.json").symlink_to(outside)
    with pytest.raises(FileNotFoundError):
        library.file("sample-run", "leak.json")
    assert not any(f["path"] == "leak.json" for f in library.inventory("sample-run"))


def test_model_only_reasoning_check_is_visible(tmp_path):
    run = tmp_path / "reasoning-check"
    write_json(run / "probe.json", {"model_id": "test/model", "reasoning_effort": "high",
                                  "usage": {"reasoning_tokens": 50}})
    library = RunLibrary(tmp_path)
    assert library.index()["runs"][0]["usage"]["reasoning_tokens"] == 50
    assert library.detail("reasoning-check")["rounds"] == []


def test_serve_launches_unified_local_viewer(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("memopt.web_server.serve", lambda *args: calls.append(args))
    serve(tmp_path, "127.0.0.1", 8765)
    assert calls == [(tmp_path, "127.0.0.1", 8765)]


@pytest.fixture
def web_server(library):
    import threading
    from memopt.web_server import make_server
    server = make_server(library.root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


def test_web_api_serves_runs_traces_and_bundled_assets(web_server):
    from urllib.request import urlopen
    from urllib.parse import urlencode
    with urlopen(web_server + "/api/runs") as response:
        assert json.load(response)["runs"][0]["id"] == "sample-run"
    with urlopen(web_server + "/api/run?id=sample-run") as response:
        assert len(json.load(response)["rounds"]) == 3
    query = urlencode({"id": "sample-run", "path": "internal/rounds/round_01/finder_trace.json"})
    with urlopen(web_server + "/api/file?" + query) as response:
        assert "Exact saved tool output" in json.load(response)["steps"][0]["observations"]
        assert response.headers["X-Content-Type-Options"] == "nosniff"
    for asset in ("/", "/app.js", "/evaluations.js", "/transcript.js", "/style.css"):
        with urlopen(web_server + asset) as response:
            assert response.status == 200
            assert len(response.read()) > 100


@pytest.mark.parametrize("path", [".env", "../../secret.json", "/etc/passwd", "internal/../.env"])
def test_web_api_rejects_unsafe_artifacts(web_server, path):
    from urllib.request import urlopen
    from urllib.parse import urlencode
    from urllib.error import HTTPError
    with pytest.raises(HTTPError) as error:
        urlopen(web_server + "/api/file?" + urlencode({"id": "sample-run", "path": path}))
    assert error.value.code in (400, 404)


def test_detail_carries_the_expert_reference_of_its_benchmark(library):
    assert library.detail("sample-run")["reference"] is None
    benchmark = library.detail("sample-run")["spec"].get("id")
    (library.root / "expert_reference.json").write_text(json.dumps({
        benchmark: {"name": "Expert", "cases": {"case": {"ms": 0.5}}}, "other": {"name": "Other", "cases": {}}}))
    assert library.detail("sample-run")["reference"] == {"name": "Expert", "cases": {"case": {"ms": 0.5}}}
    assert "expert_reference.json" not in [run["id"] for run in library.index()["runs"]]


def test_cudaforge_round_lists_its_judge_and_coder_calls(library):
    write_json(library.root / "sample-run/internal/rounds/round_02/cudaforge_calls.json",
               [{"agent": "judge", "system": "s", "user": "u", "reply": "{}"}])
    traces = library.detail("sample-run")["rounds"][2]["traces"]
    assert traces["cudaforge"] == "internal/rounds/round_02/cudaforge_calls.json"
