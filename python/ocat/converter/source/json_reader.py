from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ocat.converter.source.errors import SourceScanError

DEFAULT_JSON_LIMIT_BYTES = 16 * 1024 * 1024
INDEX_JSON_LIMIT_BYTES = 64 * 1024 * 1024


def parse_json_object(data: bytes, context: str) -> dict[str, Any]:
    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SourceScanError(f"{context}: duplicate key {key!r}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise SourceScanError(f"{context}: invalid JSON constant {value!r}")

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SourceScanError(f"{context}: expected UTF-8 JSON") from error
    try:
        value = json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError as error:
        raise SourceScanError(f"{context}: invalid JSON: {error.msg}") from error
    if not isinstance(value, dict):
        raise SourceScanError(f"{context}: expected JSON object")
    return value


def read_json_object(
    path: Path,
    *,
    max_bytes: int = DEFAULT_JSON_LIMIT_BYTES,
) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            data = stream.read(max_bytes + 1)
    except OSError as error:
        raise SourceScanError(f"{path}: cannot read file: {error}") from error
    if len(data) > max_bytes:
        raise SourceScanError(f"{path}: JSON file exceeds {max_bytes} byte limit")
    return parse_json_object(data, str(path))
