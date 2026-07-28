from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ocat.converter.source.errors import SourceScanError


def freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze_json(item) for item in value)
    return value


@dataclass(frozen=True)
class SourcePathFingerprint:
    resolved_path: Path
    size_bytes: int
    device: int
    inode: int
    modified_ns: int
    changed_ns: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.resolved_path, Path)
            or not self.resolved_path.is_absolute()
        ):
            raise SourceScanError("source resolved_path must be an absolute Path")
        for name, value in {
            "size_bytes": self.size_bytes,
            "device": self.device,
            "inode": self.inode,
            "modified_ns": self.modified_ns,
            "changed_ns": self.changed_ns,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise SourceScanError(f"source file {name} must be an integer")
        if self.size_bytes < 0:
            raise SourceScanError("source file size_bytes must be non-negative")

    @classmethod
    def from_stat(
        cls,
        stat: os.stat_result,
        *,
        resolved_path: Path,
    ) -> SourcePathFingerprint:
        return cls(
            resolved_path=resolved_path,
            size_bytes=stat.st_size,
            device=stat.st_dev,
            inode=stat.st_ino,
            modified_ns=stat.st_mtime_ns,
            changed_ns=stat.st_ctime_ns,
        )

    def matches_stat(self, stat: os.stat_result) -> bool:
        return (
            self.size_bytes == stat.st_size
            and self.device == stat.st_dev
            and self.inode == stat.st_ino
            and self.modified_ns == stat.st_mtime_ns
            and self.changed_ns == stat.st_ctime_ns
        )

    def matches_resolved_path(self, path: Path) -> bool:
        return os.path.normcase(os.fspath(self.resolved_path)) == os.path.normcase(
            os.fspath(path)
        )


@dataclass(frozen=True)
class SourceFileFingerprint:
    size_bytes: int
    device: int
    inode: int
    modified_ns: int
    changed_ns: int
    header_sha256: str

    def __post_init__(self) -> None:
        for name, value in {
            "size_bytes": self.size_bytes,
            "device": self.device,
            "inode": self.inode,
            "modified_ns": self.modified_ns,
            "changed_ns": self.changed_ns,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise SourceScanError(f"source file {name} must be an integer")
        if self.size_bytes < 0:
            raise SourceScanError("source file size_bytes must be non-negative")
        if not re.fullmatch(r"[0-9a-f]{64}", self.header_sha256):
            raise SourceScanError(
                "source file header_sha256 must be a lowercase SHA-256 digest"
            )

    @classmethod
    def from_stat(
        cls,
        stat: os.stat_result,
        *,
        header_sha256: str,
    ) -> SourceFileFingerprint:
        return cls(
            size_bytes=stat.st_size,
            device=stat.st_dev,
            inode=stat.st_ino,
            modified_ns=stat.st_mtime_ns,
            changed_ns=stat.st_ctime_ns,
            header_sha256=header_sha256,
        )

    def matches_stat(self, stat: os.stat_result) -> bool:
        return (
            self.size_bytes == stat.st_size
            and self.device == stat.st_dev
            and self.inode == stat.st_ino
            and self.modified_ns == stat.st_mtime_ns
            and self.changed_ns == stat.st_ctime_ns
        )


@dataclass(frozen=True)
class SourceTensorMetadata:
    name: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    file_offset: int
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise SourceScanError("source tensor name must not be empty")
        if not self.shard:
            raise SourceScanError(f"{self.name}: shard must not be empty")
        if not self.dtype:
            raise SourceScanError(f"{self.name}: dtype must not be empty")
        if not isinstance(self.shape, tuple):
            raise SourceScanError(f"{self.name}: shape must be a tuple")
        if any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 0
            for dimension in self.shape
        ):
            raise SourceScanError(
                f"{self.name}: shape dimensions must be non-negative integers"
            )
        if (
            isinstance(self.file_offset, bool)
            or not isinstance(self.file_offset, int)
            or self.file_offset < 0
        ):
            raise SourceScanError(
                f"{self.name}: file_offset must be a non-negative integer"
            )
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise SourceScanError(
                f"{self.name}: size_bytes must be a non-negative integer"
            )


@dataclass(frozen=True)
class ExternalModelMetadata:
    model_type: str | None
    architectures: tuple[str, ...]
    config: Mapping[str, Any]
    generation_config: Mapping[str, Any] | None
    weight_index_file: str | None
    weight_files: tuple[str, ...]
    weight_file_sizes: Mapping[str, int]
    weight_file_fingerprints: Mapping[str, SourceFileFingerprint]
    tokenizer_files: tuple[str, ...]
    tokenizer_file_fingerprints: Mapping[str, SourcePathFingerprint]
    tensors: Mapping[str, SourceTensorMetadata]
    has_remote_code: bool

    def __post_init__(self) -> None:
        if self.model_type is not None and not self.model_type:
            raise SourceScanError("model_type must not be empty")
        if not isinstance(self.architectures, tuple) or any(
            not isinstance(item, str) or not item for item in self.architectures
        ):
            raise SourceScanError("architectures must contain non-empty strings")
        if len(set(self.architectures)) != len(self.architectures):
            raise SourceScanError("architectures contains duplicates")
        if not isinstance(self.config, Mapping):
            raise SourceScanError("config must be a mapping")
        if self.generation_config is not None and not isinstance(
            self.generation_config,
            Mapping,
        ):
            raise SourceScanError("generation_config must be a mapping")
        if not isinstance(self.weight_files, tuple) or not self.weight_files:
            raise SourceScanError("weight_files must be a non-empty tuple")
        if len(set(self.weight_files)) != len(self.weight_files):
            raise SourceScanError("weight_files contains duplicates")
        if not isinstance(self.weight_file_sizes, Mapping):
            raise SourceScanError("weight_file_sizes must be a mapping")
        if set(self.weight_file_sizes) != set(self.weight_files):
            raise SourceScanError("weight_file_sizes must match weight_files")
        for path, size in self.weight_file_sizes.items():
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise SourceScanError(f"{path}: weight file size must be non-negative")
        if not isinstance(self.weight_file_fingerprints, Mapping):
            raise SourceScanError("weight_file_fingerprints must be a mapping")
        if set(self.weight_file_fingerprints) != set(self.weight_files):
            raise SourceScanError("weight_file_fingerprints must match weight_files")
        for path, fingerprint in self.weight_file_fingerprints.items():
            if not isinstance(fingerprint, SourceFileFingerprint):
                raise SourceScanError(f"{path}: expected SourceFileFingerprint")
            if fingerprint.size_bytes != self.weight_file_sizes[path]:
                raise SourceScanError(
                    f"{path}: source fingerprint size does not match weight file size"
                )
        if not isinstance(self.tokenizer_files, tuple):
            raise SourceScanError("tokenizer_files must be a tuple")
        if len(set(self.tokenizer_files)) != len(self.tokenizer_files):
            raise SourceScanError("tokenizer_files contains duplicates")
        if not isinstance(self.tokenizer_file_fingerprints, Mapping):
            raise SourceScanError("tokenizer_file_fingerprints must be a mapping")
        if set(self.tokenizer_file_fingerprints) != set(self.tokenizer_files):
            raise SourceScanError(
                "tokenizer_file_fingerprints must match tokenizer_files"
            )
        for path, fingerprint in self.tokenizer_file_fingerprints.items():
            if not isinstance(fingerprint, SourcePathFingerprint):
                raise SourceScanError(f"{path}: expected SourcePathFingerprint")
        if not isinstance(self.tensors, Mapping) or not self.tensors:
            raise SourceScanError("tensors must be a non-empty mapping")
        copied_tensors: dict[str, SourceTensorMetadata] = {}
        for name, tensor in self.tensors.items():
            if not isinstance(tensor, SourceTensorMetadata):
                raise SourceScanError(f"{name}: expected SourceTensorMetadata")
            if name != tensor.name:
                raise SourceScanError(f"{name}: tensor key does not match tensor name")
            if tensor.shard not in self.weight_file_sizes:
                raise SourceScanError(
                    f"{name}: shard {tensor.shard!r} is not a weight file"
                )
            copied_tensors[name] = tensor
        if not isinstance(self.has_remote_code, bool):
            raise SourceScanError("has_remote_code must be boolean")
        object.__setattr__(self, "config", freeze_json(dict(self.config)))
        if self.generation_config is not None:
            object.__setattr__(
                self,
                "generation_config",
                freeze_json(dict(self.generation_config)),
            )
        object.__setattr__(
            self,
            "weight_files",
            tuple(sorted(self.weight_files)),
        )
        object.__setattr__(
            self,
            "weight_file_sizes",
            MappingProxyType(dict(sorted(self.weight_file_sizes.items()))),
        )
        object.__setattr__(
            self,
            "weight_file_fingerprints",
            MappingProxyType(dict(sorted(self.weight_file_fingerprints.items()))),
        )
        object.__setattr__(
            self,
            "tokenizer_files",
            tuple(sorted(self.tokenizer_files)),
        )
        object.__setattr__(
            self,
            "tokenizer_file_fingerprints",
            MappingProxyType(dict(sorted(self.tokenizer_file_fingerprints.items()))),
        )
        object.__setattr__(
            self,
            "tensors",
            MappingProxyType(dict(sorted(copied_tensors.items()))),
        )

    @property
    def total_tensor_bytes(self) -> int:
        return sum(tensor.size_bytes for tensor in self.tensors.values())

    @property
    def total_weight_file_bytes(self) -> int:
        return sum(self.weight_file_sizes.values())

    @property
    def dtype_counts(self) -> Mapping[str, int]:
        return MappingProxyType(
            dict(
                sorted(
                    Counter(tensor.dtype for tensor in self.tensors.values()).items()
                )
            )
        )


@dataclass(frozen=True)
class ExternalModel:
    root: Path
    metadata: ExternalModelMetadata

    def __post_init__(self) -> None:
        if not self.root.is_absolute():
            raise SourceScanError("external model root must be absolute")
        if not isinstance(self.metadata, ExternalModelMetadata):
            raise SourceScanError("external model metadata has an invalid type")
