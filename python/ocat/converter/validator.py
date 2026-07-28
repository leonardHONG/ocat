from __future__ import annotations

import hashlib
import os
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from ocat.converter.errors import ArtifactValidationError
from ocat.converter.schema import (
    ActivationType,
    ArtifactManifest,
    DataType,
    ModelSpec,
    NormType,
    QuantizationSpec,
    RopeScalingType,
    SchemaError,
    TensorDescriptor,
    TensorIndex,
    TensorLayout,
    TensorRole,
)
from ocat.converter.source import (
    SourceScanError,
    parse_safetensors_header,
)
from ocat.converter.source.json_reader import parse_json_object
from ocat.converter.source.safetensors_header import SafeTensorEntry
from ocat.converter.schema.validation import (
    portable_artifact_path_key,
    relative_artifact_path,
)
from ocat.converter.schema.versions import TENSOR_INDEX_SCHEMA_VERSION

_JSON_LIMIT_BYTES = 64 * 1024 * 1024
_MAX_DENSE_DECODER_LAYERS = 4096


@dataclass(frozen=True)
class ValidatedArtifact:
    root: Path
    manifest: ArtifactManifest
    model_spec: ModelSpec
    tensor_index: TensorIndex
    quantization: QuantizationSpec


@dataclass
class _OpenedArtifactFile:
    relative_path: str
    requested_path: Path
    resolved_path: Path
    stream: BinaryIO
    initial_state: os.stat_result
    chunk_size: int

    @property
    def size_bytes(self) -> int:
        return self.initial_state.st_size

    def read_bytes(self, *, max_bytes: int) -> bytes:
        if self.size_bytes > max_bytes:
            raise ArtifactValidationError(
                f"{self.relative_path}: JSON file exceeds {max_bytes} bytes"
            )
        self.stream.seek(0)
        remaining = self.size_bytes
        chunks: list[bytes] = []
        while remaining:
            chunk = self.stream.read(min(remaining, self.chunk_size))
            if not chunk:
                raise ArtifactValidationError(
                    f"{self.relative_path}: file size changed while reading"
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        if self.stream.read(1):
            raise ArtifactValidationError(
                f"{self.relative_path}: file size changed while reading"
            )
        return b"".join(chunks)

    def hash_file(self) -> str:
        digest = hashlib.sha256()
        remaining = self.size_bytes
        self.stream.seek(0)
        while remaining:
            chunk = self.stream.read(min(remaining, self.chunk_size))
            if not chunk:
                raise ArtifactValidationError(
                    f"{self.relative_path}: file was truncated while hashing"
                )
            digest.update(chunk)
            remaining -= len(chunk)
        if self.stream.read(1):
            raise ArtifactValidationError(
                f"{self.relative_path}: file grew while hashing"
            )
        return digest.hexdigest()

    def hash_slice(self, offset: int, size: int) -> str:
        if offset < 0 or size < 0 or offset + size > self.size_bytes:
            raise ArtifactValidationError(
                f"{self.relative_path}: tensor payload is outside the file"
            )
        digest = hashlib.sha256()
        remaining = size
        self.stream.seek(offset)
        while remaining:
            chunk = self.stream.read(min(remaining, self.chunk_size))
            if not chunk:
                raise ArtifactValidationError(
                    f"{self.relative_path}: truncated tensor payload"
                )
            digest.update(chunk)
            remaining -= len(chunk)
        return digest.hexdigest()

    def verify_unchanged(self) -> None:
        current = os.fstat(self.stream.fileno())
        if not _same_file_state(self.initial_state, current):
            raise ArtifactValidationError(
                f"{self.relative_path}: artifact file changed during validation"
            )
        if _is_link_like(self.requested_path):
            raise ArtifactValidationError(
                f"{self.relative_path}: artifact path changed during validation"
            )
        try:
            resolved = self.requested_path.resolve(strict=True)
            landing = os.stat(resolved, follow_symlinks=False)
        except OSError as error:
            raise ArtifactValidationError(
                f"{self.relative_path}: artifact path changed during validation"
            ) from error
        if not _same_path(resolved, self.resolved_path) or not _same_file_state(
            self.initial_state,
            landing,
        ):
            raise ArtifactValidationError(
                f"{self.relative_path}: artifact path changed during validation"
            )


class ArtifactValidator:
    def __init__(self, *, chunk_size: int = 8 * 1024 * 1024) -> None:
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size <= 0
        ):
            raise ArtifactValidationError("chunk_size must be a positive integer")
        self._chunk_size = chunk_size

    def validate(self, artifact_directory: Path) -> ValidatedArtifact:
        try:
            root = self._resolve_root(artifact_directory)
            with ExitStack() as stack:
                manifest_file = self._open_file(root, "manifest.json", stack)
                manifest = ArtifactManifest.from_json(self._read_utf8(manifest_file))
                self._validate_file_inventory(root, manifest)
                files = {
                    record.path: self._open_file(root, record.path, stack)
                    for record in manifest.files
                }
                self._validate_file_records(manifest, files)
                model_spec = ModelSpec.from_json(
                    self._read_utf8(files[manifest.model_file])
                )
                tensor_index = TensorIndex.from_json(
                    self._read_utf8(files[manifest.tensor_index_file])
                )
                quantization = QuantizationSpec.from_json(
                    self._read_utf8(files[manifest.quantization_file])
                )
                self._validate_supported_model(
                    manifest,
                    model_spec,
                    quantization,
                )
                self._validate_semantics(model_spec, tensor_index)
                self._validate_weight_files(manifest, tensor_index, files)
                if manifest.generation_config_file is not None:
                    parse_json_object(
                        self._read_bytes(
                            files[manifest.generation_config_file],
                        ),
                        "generation_config.json",
                    )
                for opened in (manifest_file, *files.values()):
                    opened.verify_unchanged()
                return ValidatedArtifact(
                    root=root,
                    manifest=manifest,
                    model_spec=model_spec,
                    tensor_index=tensor_index,
                    quantization=quantization,
                )
        except ArtifactValidationError:
            raise
        except (SchemaError, SourceScanError, OSError, UnicodeError) as error:
            raise ArtifactValidationError(
                f"{artifact_directory}: invalid ocat artifact: {error}"
            ) from error

    def _resolve_root(self, artifact_directory: Path) -> Path:
        if _is_link_like(artifact_directory):
            raise ArtifactValidationError(
                f"{artifact_directory}: artifact root must not be a symbolic link"
            )
        try:
            root = artifact_directory.expanduser().resolve(strict=True)
        except OSError as error:
            raise ArtifactValidationError(
                f"{artifact_directory}: artifact directory does not exist"
            ) from error
        if not root.is_dir():
            raise ArtifactValidationError(f"{root}: expected artifact directory")
        manifest = root / "manifest.json"
        if not manifest.is_file() or manifest.is_symlink():
            raise ArtifactValidationError(
                f"{manifest}: required regular file is missing"
            )
        return root

    def _validate_file_inventory(
        self,
        root: Path,
        manifest: ArtifactManifest,
    ) -> None:
        actual_files: set[str] = set()
        portable_paths: dict[str, str] = {}
        for path in root.rglob("*"):
            relative = path.relative_to(root).as_posix()
            try:
                relative_artifact_path(relative, "artifact path")
            except SchemaError as error:
                raise ArtifactValidationError(str(error)) from error
            portable_key = portable_artifact_path_key(relative)
            previous = portable_paths.get(portable_key)
            if previous is not None and previous != relative:
                raise ArtifactValidationError(
                    f"artifact paths {previous!r} and {relative!r} "
                    "have a case-insensitive collision"
                )
            portable_paths[portable_key] = relative
            if _is_link_like(path):
                raise ArtifactValidationError(
                    f"{relative}: artifact symbolic links are not allowed"
                )
            if path.is_file():
                actual_files.add(relative)
            elif not path.is_dir():
                raise ArtifactValidationError(
                    f"{relative}: unsupported artifact filesystem entry"
                )
        expected_files = {"manifest.json", *(record.path for record in manifest.files)}
        missing = sorted(expected_files - actual_files)
        extra = sorted(actual_files - expected_files)
        if missing or extra:
            raise ArtifactValidationError(
                f"artifact file inventory has missing files {missing} "
                f"and unexpected files {extra}"
            )
        unlisted_weights = sorted(
            path
            for path in actual_files
            if path.endswith(".safetensors") and path not in manifest.weight_files
        )
        if unlisted_weights:
            raise ArtifactValidationError(
                f"unlisted safetensors files {unlisted_weights}"
            )

    def _validate_file_records(
        self,
        manifest: ArtifactManifest,
        files: dict[str, _OpenedArtifactFile],
    ) -> None:
        for record in manifest.files:
            opened = files[record.path]
            if opened.size_bytes != record.size_bytes:
                raise ArtifactValidationError(
                    f"{record.path}: expected {record.size_bytes} bytes, "
                    f"found {opened.size_bytes}"
                )
            digest = opened.hash_file()
            if digest != record.sha256:
                raise ArtifactValidationError(f"{record.path}: SHA-256 mismatch")

    def _validate_supported_model(
        self,
        manifest: ArtifactManifest,
        model: ModelSpec,
        quantization: QuantizationSpec,
    ) -> None:
        if manifest.source.model_type != "qwen3":
            raise ArtifactValidationError(
                f"unsupported source model type {manifest.source.model_type!r}"
            )
        if manifest.source.architectures and (
            manifest.source.architectures != ("Qwen3ForCausalLM",)
        ):
            raise ArtifactValidationError(
                f"unsupported architectures {manifest.source.architectures!r}"
            )
        if quantization != QuantizationSpec():
            raise ArtifactValidationError("quantized artifacts are not supported")
        if model.num_layers > _MAX_DENSE_DECODER_LAYERS:
            raise ArtifactValidationError(
                "model layer count exceeds the supported validation limit"
            )
        if any(
            dtype != DataType.BF16
            for dtype in (
                model.weight_dtype,
                model.activation_dtype,
                model.kv_dtype,
            )
        ):
            raise ArtifactValidationError(
                "only BF16 weight, activation, and KV dtypes are supported"
            )
        if model.norm_type != NormType.RMS_NORM:
            raise ArtifactValidationError("only RMSNorm is supported")
        if model.activation != ActivationType.SILU:
            raise ArtifactValidationError("only SiLU activation is supported")
        if model.rope.scaling_type != RopeScalingType.NONE:
            raise ArtifactValidationError("RoPE scaling is not supported")
        if model.qkv_bias:
            raise ArtifactValidationError("QKV bias is not supported")
        if not model.qk_norm:
            raise ArtifactValidationError("Qwen3 requires Q/K normalization")

    def _validate_semantics(
        self,
        model: ModelSpec,
        tensor_index: TensorIndex,
    ) -> None:
        expected: dict[
            tuple[TensorRole, int | None],
            tuple[tuple[int, ...], TensorLayout],
        ] = {}
        expected[(TensorRole.TOKEN_EMBEDDING, None)] = (
            (model.vocab_size, model.hidden_size),
            TensorLayout.ROW_MAJOR,
        )
        query_width = model.num_attention_heads * model.head_dim
        kv_width = model.num_kv_heads * model.head_dim
        for layer in range(model.num_layers):
            expected[(TensorRole.INPUT_NORM, layer)] = (
                (model.hidden_size,),
                TensorLayout.ROW_MAJOR,
            )
            expected[(TensorRole.QKV, layer)] = (
                (query_width + 2 * kv_width, model.hidden_size),
                TensorLayout.FUSED_QKV_ROW_MAJOR,
            )
            expected[(TensorRole.Q_NORM, layer)] = (
                (model.head_dim,),
                TensorLayout.ROW_MAJOR,
            )
            expected[(TensorRole.K_NORM, layer)] = (
                (model.head_dim,),
                TensorLayout.ROW_MAJOR,
            )
            expected[(TensorRole.O_PROJ, layer)] = (
                (model.hidden_size, query_width),
                TensorLayout.ROW_MAJOR,
            )
            expected[(TensorRole.POST_ATTENTION_NORM, layer)] = (
                (model.hidden_size,),
                TensorLayout.ROW_MAJOR,
            )
            expected[(TensorRole.GATE_UP, layer)] = (
                (2 * model.intermediate_size, model.hidden_size),
                TensorLayout.FUSED_GATE_UP_ROW_MAJOR,
            )
            expected[(TensorRole.DOWN, layer)] = (
                (model.hidden_size, model.intermediate_size),
                TensorLayout.ROW_MAJOR,
            )
        expected[(TensorRole.FINAL_NORM, None)] = (
            (model.hidden_size,),
            TensorLayout.ROW_MAJOR,
        )
        expected[(TensorRole.LM_HEAD, None)] = (
            (model.vocab_size, model.hidden_size),
            TensorLayout.ROW_MAJOR,
        )
        actual = {
            (descriptor.role, descriptor.layer): descriptor
            for descriptor in tensor_index.tensors.values()
        }
        missing = sorted(
            expected.keys() - actual.keys(),
            key=lambda item: (item[0].value, -1 if item[1] is None else item[1]),
        )
        extra = sorted(
            actual.keys() - expected.keys(),
            key=lambda item: (item[0].value, -1 if item[1] is None else item[1]),
        )
        if missing or extra:
            raise ArtifactValidationError(
                f"tensor semantics have missing entries {missing} "
                f"and unexpected entries {extra}"
            )
        for semantic_key, (shape, layout) in expected.items():
            descriptor = actual[semantic_key]
            if descriptor.dtype != model.weight_dtype:
                raise ArtifactValidationError(
                    f"{semantic_key}: tensor dtype does not match model weight dtype"
                )
            if descriptor.shape != shape or descriptor.layout != layout:
                raise ArtifactValidationError(
                    f"{semantic_key}: expected shape {shape} and layout "
                    f"{layout.value!r}"
                )
        embedding_name = next(
            name
            for name, descriptor in tensor_index.tensors.items()
            if descriptor.role == TensorRole.TOKEN_EMBEDDING
        )
        lm_head = next(
            descriptor
            for descriptor in tensor_index.tensors.values()
            if descriptor.role == TensorRole.LM_HEAD
        )
        if model.tied_embeddings:
            if lm_head.alias_of != embedding_name:
                raise ArtifactValidationError(
                    "tied LM head must alias the token embedding"
                )
        elif lm_head.alias_of is not None:
            raise ArtifactValidationError(
                "untied LM head must have independent physical storage"
            )

    def _validate_weight_files(
        self,
        manifest: ArtifactManifest,
        tensor_index: TensorIndex,
        files: dict[str, _OpenedArtifactFile],
    ) -> None:
        physical_by_file: dict[str, dict[str, tuple[str, TensorDescriptor]]] = {
            path: {} for path in manifest.weight_files
        }
        for name, descriptor in tensor_index.tensors.items():
            if descriptor.alias_of is not None:
                continue
            if descriptor.storage_file not in physical_by_file:
                raise ArtifactValidationError(
                    f"{name}: storage file is not listed as a weight file"
                )
            storage_key = descriptor.storage_key
            if storage_key is None:
                raise ArtifactValidationError(f"{name}: missing storage key")
            existing = physical_by_file[descriptor.storage_file].get(storage_key)
            if existing is not None:
                raise ArtifactValidationError(
                    f"{name}: physical storage is also used by {existing[0]!r}"
                )
            physical_by_file[descriptor.storage_file][storage_key] = (
                name,
                descriptor,
            )
        for relative_path, descriptors in physical_by_file.items():
            if not descriptors:
                raise ArtifactValidationError(
                    f"{relative_path}: weight shard contains no indexed tensors"
                )
            opened = files[relative_path]
            opened.stream.seek(0)
            header = parse_safetensors_header(
                opened.stream,
                file_size=opened.size_bytes,
                context=relative_path,
            )
            if header.metadata.get("format") != "ocat":
                raise ArtifactValidationError(
                    f"{relative_path}: missing ocat safetensors metadata"
                )
            if header.metadata.get("tensor_index_schema_version") != str(
                TENSOR_INDEX_SCHEMA_VERSION
            ):
                raise ArtifactValidationError(
                    f"{relative_path}: tensor index schema metadata mismatch"
                )
            missing = sorted(set(descriptors) - set(header.tensors))
            extra = sorted(set(header.tensors) - set(descriptors))
            if missing or extra:
                raise ArtifactValidationError(
                    f"{relative_path}: missing tensors {missing} "
                    f"and unexpected tensors {extra}"
                )
            data_base = 8 + header.header_size
            for storage_key, (name, descriptor) in descriptors.items():
                entry = header.tensors[storage_key]
                self._validate_storage_entry(
                    name,
                    descriptor,
                    entry,
                )
                digest = opened.hash_slice(
                    data_base + entry.data_start,
                    entry.size_bytes,
                )
                if digest != descriptor.sha256:
                    raise ArtifactValidationError(
                        f"{name}: tensor payload SHA-256 mismatch"
                    )

    def _validate_storage_entry(
        self,
        name: str,
        descriptor: TensorDescriptor,
        entry: SafeTensorEntry,
    ) -> None:
        if _artifact_dtype(entry.dtype) != descriptor.dtype:
            raise ArtifactValidationError(
                f"{name}: safetensors dtype does not match tensor index"
            )
        if entry.shape != descriptor.shape:
            raise ArtifactValidationError(
                f"{name}: safetensors shape does not match tensor index"
            )

    def _open_file(
        self,
        root: Path,
        relative_path: str,
        stack: ExitStack,
    ) -> _OpenedArtifactFile:
        requested = root.joinpath(*PurePosixPath(relative_path).parts)
        if _is_link_like(requested) or not requested.is_file():
            raise ArtifactValidationError(
                f"{relative_path}: expected regular artifact file"
            )
        resolved = requested.resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ArtifactValidationError(
                f"{relative_path}: artifact path escapes root"
            ) from error
        try:
            stream = stack.enter_context(resolved.open("rb"))
            initial = os.fstat(stream.fileno())
            landing = os.stat(resolved, follow_symlinks=False)
        except OSError as error:
            raise ArtifactValidationError(
                f"{relative_path}: cannot open artifact file"
            ) from error
        if not stat.S_ISREG(initial.st_mode) or not _same_file_state(
            initial,
            landing,
        ):
            raise ArtifactValidationError(
                f"{relative_path}: artifact path changed while opening"
            )
        try:
            resolved_after = requested.resolve(strict=True)
        except OSError as error:
            raise ArtifactValidationError(
                f"{relative_path}: artifact path changed while opening"
            ) from error
        if _is_link_like(requested) or not _same_path(resolved, resolved_after):
            raise ArtifactValidationError(
                f"{relative_path}: artifact path changed while opening"
            )
        return _OpenedArtifactFile(
            relative_path=relative_path,
            requested_path=requested,
            resolved_path=resolved,
            stream=stream,
            initial_state=initial,
            chunk_size=self._chunk_size,
        )

    def _read_utf8(self, opened: _OpenedArtifactFile) -> str:
        return self._read_bytes(opened).decode("utf-8")

    def _read_bytes(self, opened: _OpenedArtifactFile) -> bytes:
        return opened.read_bytes(max_bytes=_JSON_LIMIT_BYTES)


def validate_artifact(artifact_directory: Path) -> ValidatedArtifact:
    return ArtifactValidator().validate(artifact_directory)


def _artifact_dtype(dtype: str) -> DataType:
    values = {
        "F32": DataType.F32,
        "F16": DataType.F16,
        "BF16": DataType.BF16,
        "F8_E4M3": DataType.FP8_E4M3,
        "F8_E5M2": DataType.FP8_E5M2,
        "I8": DataType.INT8,
    }
    try:
        return values[dtype]
    except KeyError as error:
        raise ArtifactValidationError(
            f"unsupported safetensors dtype {dtype!r}"
        ) from error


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


def _is_link_like(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if is_junction is not None and is_junction():
        return True
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return False
    absolute = Path(os.path.abspath(path))
    return os.path.normcase(os.fspath(resolved)) != os.path.normcase(
        os.fspath(absolute)
    )
