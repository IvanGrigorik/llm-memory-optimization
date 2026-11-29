"""Strict schema loading and deterministic workspace answer validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any
from urllib.parse import unquote

from jsonschema import Draft202012Validator, FormatChecker

from .events import EventLogger


MAX_ANSWER_BYTES = 10 * 1024 * 1024


@dataclass(slots=True)
class AnswerValidationResult:
    ok: bool
    answer: Any = None
    errors: list[dict[str, Any]] = field(default_factory=list)


class AnswerContract:
    def __init__(self, schema_path: Path, workspace: Path, logger: EventLogger) -> None:
        self.schema_path = schema_path.resolve()
        self.answer_path = workspace.resolve() / "answer.json"
        self.logger = logger
        schema_text = self._read_schema()
        self.schema = _strict_json_loads(schema_text)
        if not isinstance(self.schema, dict):
            raise ValueError("answer schema root must be a JSON object")
        _validate_local_refs(self.schema)
        Draft202012Validator.check_schema(self.schema)
        self.canonical_schema = json.dumps(
            self.schema, ensure_ascii=False, sort_keys=True, indent=2
        )
        self.schema_sha256 = hashlib.sha256(self.canonical_schema.encode("utf-8")).hexdigest()
        self.validator = Draft202012Validator(self.schema, format_checker=FormatChecker())
        self.logger.append(
            "answer_schema_loaded",
            schema_path=str(self.schema_path),
            schema_sha256=self.schema_sha256,
        )

    def validate(self) -> AnswerValidationResult:
        # Inspect the path before opening it to reject links and special files.
        try:
            metadata = self.answer_path.lstat()
        except FileNotFoundError:
            return self._failure("missing_file", "answer.json does not exist")
        except OSError as exc:
            return self._failure("unreadable_file", f"cannot inspect answer.json: {exc}")
        if stat.S_ISLNK(metadata.st_mode):
            return self._failure("symlink", "answer.json must not be a symbolic link")
        if not stat.S_ISREG(metadata.st_mode):
            return self._failure("nonregular_file", "answer.json must be a regular file")
        if metadata.st_size > MAX_ANSWER_BYTES:
            return self._failure(
                "file_too_large",
                f"answer.json exceeds the {MAX_ANSWER_BYTES}-byte limit",
            )
        descriptor: int | None = None
        try:
            # O_NOFOLLOW stops a link swap while the file is opened.
            descriptor = os.open(
                self.answer_path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode):
                return self._failure("nonregular_file", "answer.json must be a regular file")
            if opened.st_size > MAX_ANSWER_BYTES:
                return self._failure(
                    "file_too_large",
                    f"answer.json exceeds the {MAX_ANSWER_BYTES}-byte limit",
                )
            with os.fdopen(descriptor, "rb") as handle:
                descriptor = None
                raw = handle.read(MAX_ANSWER_BYTES + 1)
            if len(raw) > MAX_ANSWER_BYTES:
                return self._failure(
                    "file_too_large",
                    f"answer.json exceeds the {MAX_ANSWER_BYTES}-byte limit",
                )
        except OSError as exc:
            return self._failure("unreadable_file", f"cannot read answer.json: {exc}")
        finally:
            if descriptor is not None:
                os.close(descriptor)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            return self._failure("invalid_utf8", f"answer.json is not valid UTF-8: {exc}")
        try:
            answer = _strict_json_loads(text)
        except (ValueError, json.JSONDecodeError) as exc:
            return self._failure("invalid_json", str(exc))

        # Return every schema error so the agent can fix them together.
        errors = [
            {
                "category": "schema_validation",
                "json_pointer": _json_pointer(error.absolute_path),
                "schema_pointer": _json_pointer(error.absolute_schema_path),
                "validator": str(error.validator),
                "message": error.message,
            }
            for error in sorted(
                self.validator.iter_errors(answer),
                key=lambda item: (
                    tuple(str(part) for part in item.absolute_path),
                    tuple(str(part) for part in item.absolute_schema_path),
                    item.message,
                ),
            )
        ]
        return AnswerValidationResult(not errors, answer=answer if not errors else None, errors=errors)

    def _read_schema(self) -> str:
        if not self.schema_path.is_file():
            raise ValueError(f"runtime.answer_schema does not exist: {self.schema_path}")
        try:
            return self.schema_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"runtime.answer_schema is unreadable: {self.schema_path}: {exc}") from exc

    @staticmethod
    def _failure(category: str, message: str) -> AnswerValidationResult:
        return AnswerValidationResult(
            False,
            errors=[{
                "category": category,
                "json_pointer": "",
                "schema_pointer": "",
                "validator": None,
                "message": message,
            }],
        )


def _strict_json_loads(text: str) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON object key: {key!r}")
            value[key] = item
        return value

    def reject_constant(value: str) -> None:
        raise ValueError(f"nonstandard JSON constant is not allowed: {value}")

    return json.loads(text, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)


def _validate_local_refs(schema: dict[str, Any]) -> None:
    references: list[str] = []
    anchors: set[str] = set()

    def collect(value: Any, *, root: bool = False) -> None:
        if isinstance(value, dict):
            if not root and "$id" in value:
                raise ValueError("nested $id values are not supported in the self-contained answer schema")
            for name in ("$anchor", "$dynamicAnchor"):
                if isinstance(value.get(name), str):
                    anchors.add(value[name])
            for name in ("$ref", "$dynamicRef", "$recursiveRef"):
                if name in value:
                    if not isinstance(value[name], str):
                        raise ValueError(f"{name} must be a string")
                    references.append(value[name])
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(schema, root=True)
    for reference in references:
        if not reference.startswith("#"):
            raise ValueError(f"external JSON Schema reference is not allowed: {reference}")
        fragment = unquote(reference[1:])
        if not fragment:
            continue
        if fragment.startswith("/"):
            _resolve_pointer(schema, fragment)
        elif fragment not in anchors:
            raise ValueError(f"unresolved local JSON Schema reference: {reference}")


def _resolve_pointer(document: Any, pointer: str) -> None:
    current = document
    for raw_part in pointer[1:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        try:
            current = current[int(part)] if isinstance(current, list) else current[part]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise ValueError(f"unresolved local JSON Schema reference: #{pointer}") from exc


def _json_pointer(parts: Any) -> str:
    encoded = [str(part).replace("~", "~0").replace("/", "~1") for part in parts]
    return "" if not encoded else "/" + "/".join(encoded)
