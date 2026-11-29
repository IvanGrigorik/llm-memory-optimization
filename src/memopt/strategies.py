"""Strategy catalog: validation, run snapshot and system-prompt rendering."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


PROMPT_ROOT = Path(__file__).with_name("memopt_prompts")
CATALOG_PATH = Path("internal/strategy_catalog.json")
METADATA_PATH = Path("internal/strategy_guidance.json")
PLACEHOLDER = "{{strategy_catalog}}"


def catalog_source(config: dict) -> str:
    settings = config.get("strategy_guidance", {})
    if not isinstance(settings, dict):
        raise ValueError("strategy_guidance must be a configuration mapping")
    if settings.get("enabled") is False:
        raise ValueError("strategy_guidance can no longer be disabled; the strategy catalog is always used")
    source = settings.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("strategy_guidance.source must be a nonempty JSON file path")
    if not isinstance(settings.get("show_catalog", True), bool):
        raise ValueError("strategy_guidance.show_catalog must be true or false")
    if not show_catalog(config) and config.get("method", "two_agent") != "single_agent":
        raise ValueError("strategy_guidance.show_catalog: false is only supported with method single_agent")
    return source


def show_catalog(config: dict) -> bool:
    """False: the single agent gets no catalog in its prompt and names its own strategies."""
    return config.get("strategy_guidance", {}).get("show_catalog", True)


def free_labels(answer) -> list[str]:
    """Strategy labels the agent chose itself (no catalog): 1-4 short, distinct names."""
    if not isinstance(answer, list) or any(not isinstance(name, str) or not name.strip() for name in answer):
        raise ValueError("strategies must be a JSON array of nonempty names")
    answer = [name.strip() for name in answer]
    if not 1 <= len(answer) <= 4:
        raise ValueError("Give 1 to 4 strategy names")
    if any(len(name) > 40 for name in answer):
        raise ValueError("Each strategy name must be at most 40 characters")
    if len({name.lower() for name in answer}) != len(answer):
        raise ValueError("Duplicate strategy names are not allowed")
    return answer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_catalog(raw: bytes, location: Path) -> dict:
    try:
        catalog = json.loads(raw, object_pairs_hook=_unique_object)
        if not isinstance(catalog, dict) or not catalog:
            raise ValueError("Expected a nonempty object keyed by bottleneck names")
        for name, entry in catalog.items():
            if not name.strip():
                raise ValueError("Bottleneck names must be nonempty")
            if not isinstance(entry, dict) or set(entry) != {"profiling signature", "fix"}:
                raise ValueError(f"{name!r} must contain exactly 'profiling signature' and 'fix'")
            if any(not isinstance(value, str) or not value.strip() for value in entry.values()):
                raise ValueError(f"{name!r} requires nonempty text for its signature and fix")
        return catalog
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid strategy catalog {location}: {exc}") from exc


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read strategy catalog {path}: {exc}") from exc


def snapshot_guidance(root: Path, config: dict) -> dict:
    """Validate before GPU/model work and copy the enabled run's reference data."""
    from .artifacts import source_hash, write_json

    source = Path(catalog_source(config)).resolve()
    raw = _read(source)
    parse_catalog(raw, source)
    # Validate the complete prompt set before leaving a partial run snapshot.
    for role, filenames in {"finder": ("system.md", "input.md"),
                            "fixer": ("system.md", "input.md", "repair_input.md"),
                            "single_agent": ("system.md", "system_no_catalog.md", "system_no_catalog_no_profile.md", "input.md")}.items():
        for filename in filenames:
            text = (PROMPT_ROOT / role / filename).read_text(encoding="utf-8")
            if filename == "system.md" and PLACEHOLDER not in text:
                raise ValueError(f"{role}/system.md is missing the {PLACEHOLDER} placeholder")
    destination = root / CATALOG_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)
    prompts = root / "internal/prompts"
    shutil.copytree(PROMPT_ROOT, prompts)
    metadata = {"prompt_set": "memopt_prompts", "source": str(source),
                "catalog_sha256": hashlib.sha256(raw).hexdigest(),
                "prompts_sha256": source_hash(prompts)}
    write_json(root / METADATA_PATH, metadata)
    return metadata


def load_guidance(root: Path, metadata: dict | None):
    """Resume from the run snapshot, never from the original catalog or prompts."""
    from .artifacts import source_hash

    if not metadata or metadata.get("prompt_set") != "memopt_prompts":
        raise ValueError("Missing strategy guidance snapshot metadata")
    try:
        saved = json.loads((root / METADATA_PATH).read_text(encoding="utf-8"))
        raw = (root / CATALOG_PATH).read_bytes()
        prompts = root / "internal/prompts"
        if (saved != metadata or hashlib.sha256(raw).hexdigest() != metadata["catalog_sha256"]
                or source_hash(prompts) != metadata["prompts_sha256"]):
            raise ValueError("Strategy guidance snapshot changed")
        catalog = parse_catalog(raw, root / CATALOG_PATH)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"Cannot use strategy guidance snapshot: {exc}") from exc
    return StrategyGuidance(catalog, metadata, prompts)


class StrategyGuidance:
    def __init__(self, catalog: dict, metadata: dict, prompt_root: Path):
        self.catalog = catalog
        self.metadata = metadata
        self.prompt_root = prompt_root

    def selection(self, answer) -> list[str]:
        try:
            if not isinstance(answer, list) or any(not isinstance(name, str) for name in answer):
                raise ValueError("strategies must be a JSON array of strategy names")
            if not answer:
                raise ValueError("Select at least one strategy to test; empty selections are not allowed")
            unknown = [name for name in answer if name not in self.catalog]
            if unknown:
                raise ValueError(f"Unknown strategy names: {unknown!r}")
            if len(set(answer)) != len(answer):
                raise ValueError("Duplicate strategy names are not allowed")
            return answer
        except ValueError as exc:
            raise ValueError(f"{exc}. Allowed names: {json.dumps(list(self.catalog), ensure_ascii=False)}") from exc

    def system_prompt(self, instructions: str) -> str:
        """Insert the full catalog into a role's system prompt at its placeholder."""
        if PLACEHOLDER not in instructions:
            raise ValueError(f"Strategy prompt is missing the {PLACEHOLDER} placeholder")
        sections = [f"## {name}\n\n### Profiling signature\n\n{entry['profiling signature'].strip()}\n\n"
                    f"### Fix\n\n{entry['fix'].strip()}" for name, entry in self.catalog.items()]
        return instructions.replace(PLACEHOLDER, "\n\n".join(sections))
