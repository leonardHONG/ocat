from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, TypeVar

from ocat.converter.schema.errors import SchemaError

EnumT = TypeVar("EnumT", bound=Enum)

_WINDOWS_RESERVED_NAMES = {
    "AUX",
    "CON",
    "CONIN$",
    "CONOUT$",
    "NUL",
    "PRN",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def load_json(text: str, context: str) -> dict[str, Any]:
    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SchemaError(f"{context}: duplicate key {key!r}")
            result[key] = value
        return result

    try:
        value = json.loads(text, object_pairs_hook=reject_duplicate_keys)
    except json.JSONDecodeError as error:
        raise SchemaError(f"{context}: invalid JSON: {error.msg}") from error
    return object_value(value, context)


def dump_json(value: Mapping[str, Any]) -> str:
    try:
        return (
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    except (TypeError, ValueError) as error:
        raise SchemaError(f"cannot encode schema as JSON: {error}") from error


def object_value(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaError(f"{field}: expected object")
    return value


def exact_keys(
    value: Mapping[str, Any],
    required: set[str],
    field: str,
) -> None:
    actual = set(value)
    missing = sorted(required - actual)
    unknown = sorted(actual - required)
    if missing:
        raise SchemaError(f"{field}: missing keys {missing}")
    if unknown:
        raise SchemaError(f"{field}: unknown keys {unknown}")


def string_value(value: Any, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise SchemaError(f"{field}: expected string")
    if not allow_empty and not value:
        raise SchemaError(f"{field}: must not be empty")
    return value


def optional_string(value: Any, field: str) -> str | None:
    if value is None:
        return None
    return string_value(value, field)


def bool_value(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaError(f"{field}: expected boolean")
    return value


def int_value(value: Any, field: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"{field}: expected integer")
    if minimum is not None and value < minimum:
        raise SchemaError(f"{field}: expected value >= {minimum}")
    return value


def float_value(
    value: Any,
    field: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"{field}: expected number")
    result = float(value)
    if not math.isfinite(result):
        raise SchemaError(f"{field}: expected finite number")
    if minimum is not None and result < minimum:
        raise SchemaError(f"{field}: expected value >= {minimum}")
    if strictly_positive and result <= 0:
        raise SchemaError(f"{field}: expected positive value")
    return result


def enum_value(enum_type: type[EnumT], value: Any, field: str) -> EnumT:
    raw = string_value(value, field)
    try:
        return enum_type(raw)
    except ValueError as error:
        choices = [item.value for item in enum_type]
        raise SchemaError(f"{field}: expected one of {choices}") from error


def string_tuple(
    value: Any,
    field: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SchemaError(f"{field}: expected array")
    result = tuple(
        string_value(item, f"{field}[{index}]") for index, item in enumerate(value)
    )
    if not allow_empty and not result:
        raise SchemaError(f"{field}: must not be empty")
    return result


def relative_artifact_path(value: Any, field: str) -> str:
    raw = string_value(value, field)
    if "\\" in raw:
        raise SchemaError(f"{field}: artifact paths must use '/'")
    if ":" in raw:
        raise SchemaError(f"{field}: artifact paths must not contain ':'")
    if any(
        ord(character) < 32 or ord(character) > 126 or character in '<>"|?*'
        for character in raw
    ):
        raise SchemaError(f"{field}: artifact paths contain a nonportable character")
    path = PurePosixPath(raw)
    if (
        path.is_absolute()
        or PureWindowsPath(raw).drive
        or str(path) != raw
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise SchemaError(f"{field}: expected normalized relative artifact path")
    for part in path.parts:
        if part.endswith((".", " ")):
            raise SchemaError(
                f"{field}: artifact path components must not end with '.' or space"
            )
        stem = part.split(".", 1)[0].rstrip(" ")
        if stem.upper() in _WINDOWS_RESERVED_NAMES:
            raise SchemaError(
                f"{field}: artifact path component {part!r} is a reserved Windows name"
            )
    return raw


def portable_artifact_path_key(value: str) -> str:
    return value.casefold()


def reject_portable_path_collisions(
    paths: Iterable[str],
    field: str,
) -> None:
    seen: dict[str, str] = {}
    for path in paths:
        key = portable_artifact_path_key(path)
        previous = seen.get(key)
        if previous is not None and previous != path:
            raise SchemaError(
                f"{field}: paths {previous!r} and {path!r} "
                "have a case-insensitive collision"
            )
        seen[key] = path


def optional_artifact_path(value: Any, field: str) -> str | None:
    if value is None:
        return None
    return relative_artifact_path(value, field)


def require_version(value: Any, expected: int, field: str) -> None:
    actual = int_value(value, field, minimum=1)
    if actual != expected:
        raise SchemaError(f"{field}: unsupported version {actual}, expected {expected}")
