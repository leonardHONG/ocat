from __future__ import annotations

import os
import stat
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ocat.converter.schema.errors import SchemaError
from ocat.converter.schema.validation import (
    portable_artifact_path_key,
    relative_artifact_path,
)
from ocat.converter.source.errors import SourceScanError
from ocat.converter.source.json_reader import (
    INDEX_JSON_LIMIT_BYTES,
    read_json_object,
)
from ocat.converter.source.metadata import (
    ExternalModel,
    ExternalModelMetadata,
    SourceFileFingerprint,
    SourcePathFingerprint,
    SourceTensorMetadata,
)
from ocat.converter.source.safetensors_header import (
    SafeTensorsHeader,
    read_safetensors_header,
)

_TOKENIZER_FILE_NAMES = {
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
}
_MAX_TOKENIZER_FILES = 256


class SourceScanner:
    def scan(self, model_directory: Path) -> ExternalModel:
        root = self._resolve_root(model_directory)
        config = self._read_required_config(root)
        generation_config = self._read_generation_config(root)
        model_type = self._read_model_type(config)
        architectures = self._read_architectures(config)
        (
            weight_index_file,
            weight_files,
            weight_file_sizes,
            weight_file_fingerprints,
            tensors,
        ) = self._scan_weights(root)
        tokenizer_files, tokenizer_file_fingerprints = self._find_tokenizer_files(root)
        metadata = ExternalModelMetadata(
            model_type=model_type,
            architectures=architectures,
            config=config,
            generation_config=generation_config,
            weight_index_file=weight_index_file,
            weight_files=weight_files,
            weight_file_sizes=weight_file_sizes,
            weight_file_fingerprints=weight_file_fingerprints,
            tokenizer_files=tokenizer_files,
            tokenizer_file_fingerprints=tokenizer_file_fingerprints,
            tensors=tensors,
            has_remote_code=self._has_remote_code(config),
        )
        return ExternalModel(root=root, metadata=metadata)

    def _resolve_root(self, model_directory: Path) -> Path:
        try:
            root = model_directory.expanduser().resolve(strict=True)
        except OSError as error:
            raise SourceScanError(
                f"{model_directory}: model directory does not exist"
            ) from error
        if not root.is_dir():
            raise SourceScanError(f"{root}: expected model directory")
        return root

    def _read_required_config(self, root: Path) -> dict[str, Any]:
        path = root / "config.json"
        if not path.is_file():
            raise SourceScanError(f"{path}: required file is missing")
        self._validate_source_path(root, path, "config.json")
        return read_json_object(path)

    def _read_generation_config(
        self,
        root: Path,
    ) -> dict[str, Any] | None:
        path = root / "generation_config.json"
        if not path.exists():
            return None
        if not path.is_file():
            raise SourceScanError(f"{path}: expected regular file")
        self._validate_source_path(root, path, "generation_config.json")
        return read_json_object(path)

    def _read_model_type(self, config: dict[str, Any]) -> str | None:
        value = config.get("model_type")
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise SourceScanError("config.json: model_type must be a non-empty string")
        return value

    def _read_architectures(
        self,
        config: dict[str, Any],
    ) -> tuple[str, ...]:
        value = config.get("architectures")
        if value is None:
            return ()
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item for item in value
        ):
            raise SourceScanError(
                "config.json: architectures must be an array of strings"
            )
        if len(set(value)) != len(value):
            raise SourceScanError("config.json: architectures contains duplicates")
        return tuple(value)

    def _has_remote_code(self, config: dict[str, Any]) -> bool:
        value = config.get("auto_map")
        if value is None:
            return False
        if not isinstance(value, dict):
            raise SourceScanError("config.json: auto_map must be an object")
        return bool(value)

    def _scan_weights(
        self,
        root: Path,
    ) -> tuple[
        str | None,
        tuple[str, ...],
        dict[str, int],
        dict[str, SourceFileFingerprint],
        dict[str, SourceTensorMetadata],
    ]:
        index_files = sorted(root.glob("*.safetensors.index.json"))
        index_files = [path for path in index_files if path.is_file()]
        if len(index_files) > 1:
            names = [path.name for path in index_files]
            raise SourceScanError(
                f"{root}: multiple safetensors index files found: {names}"
            )
        canonical_index = root / "model.safetensors.index.json"
        canonical_weight = root / "model.safetensors"
        if canonical_index in index_files and canonical_weight.is_file():
            raise SourceScanError(
                f"{root}: model.safetensors and "
                "model.safetensors.index.json are both present"
            )
        if canonical_weight.is_file() and index_files:
            raise SourceScanError(
                f"{root}: a single-file model and a safetensors index are both present"
            )
        if index_files:
            index_path = index_files[0]
            self._validate_source_path(root, index_path, index_path.name)
            result = self._scan_sharded(root, index_path)
            self._validate_index_weight_files(
                root,
                index_path,
                result[1],
            )
            return result
        return self._scan_single(root)

    def _scan_single(
        self,
        root: Path,
    ) -> tuple[
        None,
        tuple[str, ...],
        dict[str, int],
        dict[str, SourceFileFingerprint],
        dict[str, SourceTensorMetadata],
    ]:
        candidates = sorted(
            path for path in root.glob("*.safetensors") if path.is_file()
        )
        if not candidates:
            if any(root.glob("*.bin")) or any(root.glob("*.pt")):
                raise SourceScanError(
                    f"{root}: pickle weight files are not supported; "
                    "safetensors is required"
                )
            raise SourceScanError(f"{root}: no safetensors weight file found")
        if len(candidates) > 1:
            names = [path.name for path in candidates]
            raise SourceScanError(
                f"{root}: multiple safetensors files without an index: {names}"
            )
        weight_file = candidates[0]
        self._validate_source_path(root, weight_file, weight_file.name)
        relative = weight_file.relative_to(root).as_posix()
        header = read_safetensors_header(weight_file)
        if not header.tensors:
            raise SourceScanError(f"{weight_file}: no tensors found")
        if header.file_fingerprint is None:
            raise SourceScanError(f"{weight_file}: source fingerprint is unavailable")
        tensors = self._source_tensors(relative, header)
        return (
            None,
            (relative,),
            {relative: header.file_size},
            {relative: header.file_fingerprint},
            tensors,
        )

    def _scan_sharded(
        self,
        root: Path,
        index_path: Path,
    ) -> tuple[
        str,
        tuple[str, ...],
        dict[str, int],
        dict[str, SourceFileFingerprint],
        dict[str, SourceTensorMetadata],
    ]:
        index = read_json_object(
            index_path,
            max_bytes=INDEX_JSON_LIMIT_BYTES,
        )
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise SourceScanError(
                f"{index_path}: weight_map must be a non-empty object"
            )
        shard_tensors: dict[str, set[str]] = defaultdict(set)
        for tensor_name, shard_value in weight_map.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise SourceScanError(
                    f"{index_path}: tensor names must be non-empty strings"
                )
            shard = self._relative_path(
                shard_value,
                f"{index_path}: weight_map[{tensor_name!r}]",
            )
            if not shard.endswith(".safetensors"):
                raise SourceScanError(
                    f"{index_path}: shard {shard!r} is not a safetensors file"
                )
            shard_tensors[shard].add(tensor_name)
        tensors: dict[str, SourceTensorMetadata] = {}
        weight_file_sizes: dict[str, int] = {}
        weight_file_fingerprints: dict[str, SourceFileFingerprint] = {}
        resolved_shards: dict[Path, str] = {}
        for shard in sorted(shard_tensors):
            shard_path = root.joinpath(*PurePosixPath(shard).parts)
            if not shard_path.is_file():
                raise SourceScanError(
                    f"{index_path}: referenced shard {shard!r} is missing"
                )
            self._validate_source_path(root, shard_path, shard)
            try:
                resolved_shard = shard_path.resolve(strict=True)
            except OSError as error:
                raise SourceScanError(
                    f"{index_path}: cannot resolve shard {shard!r}"
                ) from error
            previous_shard = resolved_shards.get(resolved_shard)
            if previous_shard is not None:
                raise SourceScanError(
                    f"{index_path}: shards {previous_shard!r} and "
                    f"{shard!r} resolve to the same file"
                )
            resolved_shards[resolved_shard] = shard
            header = read_safetensors_header(shard_path)
            if header.file_fingerprint is None:
                raise SourceScanError(
                    f"{shard_path}: source fingerprint is unavailable"
                )
            expected_names = shard_tensors[shard]
            actual_names = set(header.tensors)
            missing = sorted(expected_names - actual_names)
            extra = sorted(actual_names - expected_names)
            if missing or extra:
                raise SourceScanError(
                    f"{index_path}: shard {shard!r} has missing tensors "
                    f"{missing} and unindexed tensors {extra}"
                )
            for name, tensor in self._source_tensors(
                shard,
                header,
            ).items():
                if name in tensors:
                    raise SourceScanError(
                        f"{index_path}: tensor {name!r} appears in multiple shards"
                    )
                tensors[name] = tensor
            weight_file_sizes[shard] = header.file_size
            weight_file_fingerprints[shard] = header.file_fingerprint
        self._validate_index_total_size(index, tensors, index_path)
        return (
            index_path.relative_to(root).as_posix(),
            tuple(sorted(shard_tensors)),
            weight_file_sizes,
            weight_file_fingerprints,
            tensors,
        )

    def _validate_index_weight_files(
        self,
        root: Path,
        index_path: Path,
        referenced_files: tuple[str, ...],
    ) -> None:
        discovered_files = {
            path.relative_to(root).as_posix()
            for path in root.rglob("*.safetensors")
            if path.is_file()
        }
        unreferenced_files = sorted(discovered_files - set(referenced_files))
        if unreferenced_files:
            raise SourceScanError(
                f"{index_path}: unreferenced safetensors files {unreferenced_files}"
            )

    def _validate_index_total_size(
        self,
        index: dict[str, Any],
        tensors: dict[str, SourceTensorMetadata],
        index_path: Path,
    ) -> None:
        metadata = index.get("metadata")
        if metadata is None:
            return
        if not isinstance(metadata, dict):
            raise SourceScanError(f"{index_path}: metadata must be an object")
        total_size = metadata.get("total_size")
        if total_size is None:
            return
        if (
            isinstance(total_size, bool)
            or not isinstance(total_size, int)
            or total_size < 0
        ):
            raise SourceScanError(
                f"{index_path}: metadata.total_size must be a non-negative integer"
            )
        actual_size = sum(tensor.size_bytes for tensor in tensors.values())
        if total_size != actual_size:
            raise SourceScanError(
                f"{index_path}: metadata.total_size is {total_size}, "
                f"but tensor data contains {actual_size} bytes"
            )

    def _source_tensors(
        self,
        shard: str,
        header: SafeTensorsHeader,
    ) -> dict[str, SourceTensorMetadata]:
        data_base = 8 + header.header_size
        return {
            name: SourceTensorMetadata(
                name=name,
                shard=shard,
                dtype=entry.dtype,
                shape=entry.shape,
                file_offset=data_base + entry.data_start,
                size_bytes=entry.size_bytes,
            )
            for name, entry in header.tensors.items()
        }

    def _find_tokenizer_files(
        self,
        root: Path,
    ) -> tuple[tuple[str, ...], dict[str, SourcePathFingerprint]]:
        files: dict[str, SourcePathFingerprint] = {}
        destinations: dict[str, str] = {}
        for name in _TOKENIZER_FILE_NAMES:
            path = root / name
            if path.is_file():
                self._add_tokenizer_file(
                    root,
                    path,
                    name,
                    files,
                    destinations,
                )
        tokenizer_directory = root / "tokenizer"
        if tokenizer_directory.is_dir():
            self._validate_source_path(
                root,
                tokenizer_directory,
                "tokenizer",
            )
            for path in tokenizer_directory.rglob("*"):
                if path.is_file():
                    relative = path.relative_to(root).as_posix()
                    self._add_tokenizer_file(
                        root,
                        path,
                        relative,
                        files,
                        destinations,
                    )
                    if len(files) > _MAX_TOKENIZER_FILES:
                        raise SourceScanError(
                            f"{tokenizer_directory}: too many tokenizer files"
                        )
        ordered = tuple(sorted(files))
        return ordered, {path: files[path] for path in ordered}

    def _add_tokenizer_file(
        self,
        root: Path,
        path: Path,
        relative: str,
        files: dict[str, SourcePathFingerprint],
        destinations: dict[str, str],
    ) -> None:
        normalized = self._relative_path(relative, f"{relative}: tokenizer path")
        suffix = normalized.removeprefix("tokenizer/")
        destination = f"tokenizer/{suffix}"
        try:
            relative_artifact_path(destination, "tokenizer destination")
        except SchemaError as error:
            raise SourceScanError(str(error)) from error
        key = portable_artifact_path_key(destination)
        previous = destinations.get(key)
        if previous is not None and previous != normalized:
            raise SourceScanError(
                f"tokenizer sources {previous!r} and {normalized!r} "
                "have a case-insensitive destination collision"
            )
        destinations[key] = normalized
        files[normalized] = self._fingerprint_source_path(
            root,
            path,
            normalized,
        )

    def _fingerprint_source_path(
        self,
        root: Path,
        path: Path,
        context: str,
    ) -> SourcePathFingerprint:
        resolved_before = self._validate_source_path(root, path, context)
        try:
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise SourceScanError(f"{context}: expected regular source file")
                resolved_open = self._validate_source_path(root, path, context)
                if not _same_path(resolved_before, resolved_open):
                    raise SourceScanError(
                        f"{context}: source path target changed during scan"
                    )
                landing = os.stat(resolved_open, follow_symlinks=False)
                if not _same_file_state(before, landing):
                    raise SourceScanError(
                        f"{context}: source path target changed during scan"
                    )
                fingerprint = SourcePathFingerprint.from_stat(
                    before,
                    resolved_path=resolved_open,
                )
                after = os.fstat(stream.fileno())
                if not fingerprint.matches_stat(after):
                    raise SourceScanError(f"{context}: source file changed during scan")
        except SourceScanError:
            raise
        except OSError as error:
            raise SourceScanError(f"{context}: cannot inspect source file") from error
        resolved_after = self._validate_source_path(root, path, context)
        if not fingerprint.matches_resolved_path(resolved_after):
            raise SourceScanError(f"{context}: source path target changed during scan")
        try:
            landing_after = os.stat(resolved_after, follow_symlinks=False)
        except OSError as error:
            raise SourceScanError(f"{context}: cannot inspect source file") from error
        if not fingerprint.matches_stat(landing_after):
            raise SourceScanError(f"{context}: source file changed during scan")
        return fingerprint

    def _validate_source_path(
        self,
        root: Path,
        path: Path,
        context: str,
    ) -> Path:
        try:
            resolved = path.resolve(strict=True)
        except OSError as error:
            raise SourceScanError(f"{context}: cannot resolve source path") from error
        if self._is_within(resolved, root):
            return resolved
        blob_root = self._hf_cache_blob_root(root)
        if blob_root is not None and self._is_within(resolved, blob_root):
            return resolved
        raise SourceScanError(f"{context}: symbolic link escapes the model source")

    def _hf_cache_blob_root(self, root: Path) -> Path | None:
        for candidate in (root, *root.parents):
            snapshots = candidate.parent
            repository = snapshots.parent
            if snapshots.name == "snapshots" and repository.name.startswith("models--"):
                blobs = repository / "blobs"
                if blobs.is_dir() and not blobs.is_symlink():
                    resolved_repository = repository.resolve()
                    resolved_blobs = blobs.resolve()
                    if resolved_blobs.parent == resolved_repository:
                        return resolved_blobs
        return None

    def _is_within(self, path: Path, directory: Path) -> bool:
        try:
            path.relative_to(directory)
        except ValueError:
            return False
        return True

    def _relative_path(self, value: Any, context: str) -> str:
        if not isinstance(value, str) or not value:
            raise SourceScanError(f"{context}: expected non-empty relative path")
        if "\\" in value or any(ord(character) < 32 for character in value):
            raise SourceScanError(f"{context}: expected normalized relative path")
        path = PurePosixPath(value)
        if (
            path.is_absolute()
            or PureWindowsPath(value).drive
            or str(path) != value
            or not path.parts
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise SourceScanError(f"{context}: expected normalized relative path")
        return value


def _same_file_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_size == right.st_size
        and left.st_dev == right.st_dev
        and left.st_ino == right.st_ino
        and left.st_mtime_ns == right.st_mtime_ns
        and left.st_ctime_ns == right.st_ctime_ns
    )


def _same_path(left: Path, right: Path) -> bool:
    return os.path.normcase(os.fspath(left)) == os.path.normcase(os.fspath(right))
