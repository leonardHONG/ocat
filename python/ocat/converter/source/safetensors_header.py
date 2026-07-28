from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass, replace
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO

from ocat.converter.source.errors import SourceScanError
from ocat.converter.source.json_reader import parse_json_object
from ocat.converter.source.metadata import SourceFileFingerprint

MAX_SAFETENSORS_HEADER_BYTES = 100_000_000

_DTYPE_SIZE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class SafeTensorEntry:
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def size_bytes(self) -> int:
        return self.data_end - self.data_start


@dataclass(frozen=True)
class SafeTensorsHeader:
    file_size: int
    header_size: int
    header_sha256: str
    metadata: Mapping[str, str]
    tensors: Mapping[str, SafeTensorEntry]
    file_fingerprint: SourceFileFingerprint | None = None


def parse_safetensors_header(
    stream: BinaryIO,
    *,
    file_size: int,
    context: str,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> SafeTensorsHeader:
    prefix = _read_exact(stream, 8)
    if len(prefix) != 8:
        raise SourceScanError(f"{context}: file is too small for a safetensors header")
    header_size = struct.unpack("<Q", prefix)[0]
    if header_size == 0:
        raise SourceScanError(f"{context}: safetensors header is empty")
    if header_size > max_header_bytes:
        raise SourceScanError(
            f"{context}: safetensors header exceeds {max_header_bytes} bytes"
        )
    if header_size > file_size - 8:
        raise SourceScanError(f"{context}: safetensors header exceeds file size")
    header_data = _read_exact(stream, header_size)
    if len(header_data) != header_size:
        raise SourceScanError(f"{context}: truncated safetensors header")
    if not header_data.startswith(b"{"):
        raise SourceScanError(f"{context}: safetensors header must start with '{{'")
    unpadded_header = header_data.rstrip(b" ")
    if not unpadded_header.endswith(b"}"):
        raise SourceScanError(
            f"{context}: safetensors header padding must contain only spaces"
        )
    document = parse_json_object(unpadded_header, f"{context} header")
    data_size = file_size - 8 - header_size
    metadata = _parse_metadata(document.pop("__metadata__", None), context)
    tensors: dict[str, SafeTensorEntry] = {}
    for name, raw_entry in document.items():
        tensors[name] = _parse_tensor_entry(
            name,
            raw_entry,
            data_size=data_size,
            context=context,
        )
    _validate_data_ranges(tensors, data_size=data_size, context=context)
    return SafeTensorsHeader(
        file_size=file_size,
        header_size=header_size,
        header_sha256=hashlib.sha256(prefix + header_data).hexdigest(),
        metadata=MappingProxyType(metadata),
        tensors=MappingProxyType(tensors),
    )


def read_safetensors_header(path: Path) -> SafeTensorsHeader:
    try:
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            header = parse_safetensors_header(
                stream,
                file_size=before.st_size,
                context=str(path),
            )
            after = os.fstat(stream.fileno())
            if not _same_file_state(before, after):
                raise SourceScanError(
                    f"{path}: safetensors file changed while reading its header"
                )
            return replace(
                header,
                file_fingerprint=SourceFileFingerprint.from_stat(
                    after,
                    header_sha256=header.header_sha256,
                ),
            )
    except SourceScanError:
        raise
    except OSError as error:
        raise SourceScanError(
            f"{path}: cannot read safetensors file: {error}"
        ) from error


def _parse_metadata(value: Any, context: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise SourceScanError(f"{context}: __metadata__ must be an object")
    metadata: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise SourceScanError(
                f"{context}: __metadata__ keys and values must be strings"
            )
        metadata[key] = item
    return metadata


def _parse_tensor_entry(
    name: str,
    value: Any,
    *,
    data_size: int,
    context: str,
) -> SafeTensorEntry:
    if not name:
        raise SourceScanError(f"{context}: tensor name must not be empty")
    if not isinstance(value, dict):
        raise SourceScanError(f"{context}: tensor {name!r} metadata must be an object")
    expected_keys = {"dtype", "shape", "data_offsets"}
    actual_keys = set(value)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unknown = sorted(actual_keys - expected_keys)
        raise SourceScanError(
            f"{context}: tensor {name!r} has missing keys {missing} "
            f"and unknown keys {unknown}"
        )
    dtype = value["dtype"]
    if not isinstance(dtype, str) or not dtype:
        raise SourceScanError(
            f"{context}: tensor {name!r} dtype must be a non-empty string"
        )
    raw_shape = value["shape"]
    if not isinstance(raw_shape, list):
        raise SourceScanError(f"{context}: tensor {name!r} shape must be an array")
    shape: list[int] = []
    for dimension in raw_shape:
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 0
        ):
            raise SourceScanError(f"{context}: tensor {name!r} shape is invalid")
        shape.append(dimension)
    offsets = value["data_offsets"]
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise SourceScanError(
            f"{context}: tensor {name!r} data_offsets must have two items"
        )
    if any(
        isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
        for offset in offsets
    ):
        raise SourceScanError(f"{context}: tensor {name!r} data_offsets are invalid")
    data_start, data_end = offsets
    if data_start > data_end or data_end > data_size:
        raise SourceScanError(
            f"{context}: tensor {name!r} data_offsets are out of bounds"
        )
    dtype_size = _DTYPE_SIZE_BYTES.get(dtype)
    if dtype_size is not None:
        expected_size = _expected_size(
            shape,
            dtype_size=dtype_size,
            span_size=data_end - data_start,
        )
        if data_end - data_start != expected_size:
            raise SourceScanError(
                f"{context}: tensor {name!r} byte size does not match dtype and shape"
            )
    return SafeTensorEntry(
        dtype=dtype,
        shape=tuple(shape),
        data_start=data_start,
        data_end=data_end,
    )


def _validate_data_ranges(
    tensors: Mapping[str, SafeTensorEntry],
    *,
    data_size: int,
    context: str,
) -> None:
    ranges = sorted(
        (
            entry.data_start,
            entry.data_end,
            name,
        )
        for name, entry in tensors.items()
    )
    cursor = 0
    for start, end, name in ranges:
        if start < cursor:
            raise SourceScanError(f"{context}: tensor {name!r} overlaps another tensor")
        if start > cursor:
            raise SourceScanError(f"{context}: tensor data contains an unindexed gap")
        cursor = end
    if cursor != data_size:
        raise SourceScanError(
            f"{context}: tensor data does not cover the complete file"
        )


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _expected_size(
    shape: list[int],
    *,
    dtype_size: int,
    span_size: int,
) -> int:
    if any(dimension == 0 for dimension in shape):
        return 0
    max_elements = span_size // dtype_size
    element_count = 1
    for dimension in shape:
        if dimension and element_count > max_elements // dimension:
            return span_size + 1
        element_count *= dimension
    return element_count * dtype_size


def _same_file_state(first: os.stat_result, second: os.stat_result) -> bool:
    return (
        first.st_size == second.st_size
        and first.st_dev == second.st_dev
        and first.st_ino == second.st_ino
        and first.st_mtime_ns == second.st_mtime_ns
        and first.st_ctime_ns == second.st_ctime_ns
    )
