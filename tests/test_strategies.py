"""Catalog validation and immutable guidance boundaries, without GPU/model calls."""
import json
from pathlib import Path
import tomllib

import pytest

from memopt.config import load_config
from memopt.strategies import (
    CATALOG_PATH, METADATA_PATH, PROMPT_ROOT, StrategyGuidance, catalog_source,
    load_guidance, parse_catalog, snapshot_guidance,
)


CATALOG = {
    "Uncoalesced access": {"profiling signature": "excessive sectors", "fix": "coalesce indexing"},
    "Bank conflicts": {"profiling signature": "shared conflicts", "fix": "pad shared rows"},
}


@pytest.fixture
def guidance():
    return StrategyGuidance(CATALOG, {}, PROMPT_ROOT)


@pytest.mark.parametrize("answer", [["Bank conflicts"], list(CATALOG)])
def test_selection_accepts_exact_catalog_names(guidance, answer):
    assert guidance.selection(answer) == answer


@pytest.mark.parametrize("answer", [
    [], "[]", {}, None, 3, '["Bank conflicts"]', [False], [None], [["Bank conflicts"]],
    ["Bank conflicts", "Bank conflicts"], ["Bank conflicts", "wrong"],
    ["bank conflicts"], [" Bank conflicts"], ["Bank conflicts "],
])
def test_invalid_selection_rejects_whole_response_with_allowed_names(guidance, answer):
    with pytest.raises(ValueError, match="Allowed names:") as error:
        guidance.selection(answer)
    assert "Bank conflicts" in str(error.value) and "Uncoalesced access" in str(error.value)


def test_full_catalog_is_rendered_into_both_system_prompts(guidance):
    for role in ("finder", "fixer"):
        prompt = guidance.system_prompt((PROMPT_ROOT / role / "system.md").read_text(encoding="utf-8"))
        assert "{{strategy_catalog}}" not in prompt
        for name, entry in CATALOG.items():
            assert f"## {name}" in prompt
            assert entry["profiling signature"] in prompt and entry["fix"] in prompt
    with pytest.raises(ValueError, match="placeholder"):
        guidance.system_prompt("no placeholder here")


@pytest.mark.parametrize("raw", [
    b"not JSON", b"[]", b"{}", b"null", b'"text"',
    b'{"": {"profiling signature": "s", "fix": "f"}}',
    b'{"B": {"profiling signature": "s"}}',
    b'{"B": {"profiling signature": "s", "fix": "f", "other": "x"}}',
    b'{"B": {"profiling signature": [], "fix": "f"}}',
    b'{"B": {"profiling signature": "s", "fix": " "}}',
    b'{"B": {}, "B": {}}',
    b'{"B": {"profiling signature": "s", "fix": "f", "fix": "g"}}',
    b"\xff",
])
def test_bad_catalogs_fail_with_file_context(raw):
    with pytest.raises(ValueError, match="Invalid strategy catalog catalog.json"):
        parse_catalog(raw, Path("catalog.json"))


def test_project_catalog_supports_all_nine_entries():
    path = Path(__file__).resolve().parents[1] / "memory_optimization_strategy.json"
    catalog = parse_catalog(path.read_bytes(), path)
    assert len(catalog) == 9
    assert StrategyGuidance(catalog, {}, PROMPT_ROOT).selection(list(catalog)) == list(catalog)


def test_catalog_is_always_used_and_cannot_be_disabled():
    assert load_config()["strategy_guidance"]["source"] == "memory_optimization_strategy.json"
    with pytest.raises(ValueError, match="can no longer be disabled"):
        load_config(overrides={"strategy_guidance": {"enabled": False}})
    assert catalog_source({"strategy_guidance": {"enabled": True, "source": "c.json"}}) == "c.json"


@pytest.mark.parametrize("settings", [None, [], "enabled", {"source": ""}, {"source": 3}])
def test_invalid_guidance_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match="strategy_guidance"):
        load_config(overrides={"strategy_guidance": settings})


def test_method_is_two_agent_or_single_agent():
    assert load_config(overrides={"method": "single_agent"})["method"] == "single_agent"
    with pytest.raises(ValueError, match="method must be two_agent"):
        load_config(overrides={"method": "three_agent"})
    with pytest.raises(ValueError, match="agent_steps.single_agent"):
        load_config(overrides={"method": "single_agent", "agent_steps": {"single_agent": 0}})


def test_snapshot_survives_removed_original_and_changed_working_directory(tmp_path, monkeypatch):
    source = tmp_path / "catalog.json"
    source.write_text(json.dumps(CATALOG))
    monkeypatch.chdir(tmp_path)
    config = {"strategy_guidance": {"source": "catalog.json"}}
    root = tmp_path / "run"
    metadata = snapshot_guidance(root, config)
    source.unlink()
    monkeypatch.chdir(root)
    restored = load_guidance(root, metadata)
    assert restored.catalog == CATALOG
    assert restored.prompt_root == root / "internal/prompts"
    assert metadata["source"] == str(source)
    assert metadata["prompt_set"] == "memopt_prompts"


@pytest.mark.parametrize("changed", ["catalog", "prompt", "metadata", "missing"])
def test_changed_or_missing_snapshots_are_rejected(tmp_path, changed):
    source = tmp_path / "catalog.json"
    source.write_text(json.dumps(CATALOG))
    config = {"strategy_guidance": {"source": str(source)}}
    root = tmp_path / "run"
    metadata = snapshot_guidance(root, config)
    if changed == "catalog":
        (root / CATALOG_PATH).write_text(json.dumps({"Different": CATALOG["Bank conflicts"]}))
    elif changed == "prompt":
        (root / "internal/prompts/finder/system.md").write_text("changed")
    elif changed == "metadata":
        (root / METADATA_PATH).write_text("{}")
    else:
        (root / CATALOG_PATH).unlink()
    with pytest.raises(ValueError, match="snapshot"):
        load_guidance(root, metadata)


def test_enabled_snapshot_requires_checkpoint_metadata(tmp_path):
    with pytest.raises(ValueError, match="snapshot metadata"):
        load_guidance(tmp_path, None)


def test_strategy_prompts_are_included_in_package_data():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text())
    patterns = config["tool"]["setuptools"]["package-data"]["memopt"]
    for role, names in {"finder": ["system.md", "input.md"],
                        "fixer": ["system.md", "input.md", "repair_input.md"]}.items():
        for name in names:
            path = Path("memopt_prompts") / role / name
            assert any(path.match(pattern) for pattern in patterns)
            assert (PROMPT_ROOT / role / name).is_file()
