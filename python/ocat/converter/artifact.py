from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from ocat.converter.errors import ConversionError
from ocat.converter.importer import ImportedModel, import_external_model
from ocat.converter.safetensors_writer import SafeTensorsArtifactWriter
from ocat.converter.schema import (
    ArtifactFile,
    ArtifactManifest,
    QuantizationSpec,
    SourceModel,
)
from ocat.converter.schema.validation import portable_artifact_path_key
from ocat.converter.source import SourcePathFingerprint, SourceScanner


DEFAULT_MAX_SHARD_SIZE = 1024 * 1024 * 1024
DEFAULT_COPY_CHUNK_SIZE = 8 * 1024 * 1024


def build_artifact(
    model_directory: Path,
    output_directory: Path,
    *,
    max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
    chunk_size: int = DEFAULT_COPY_CHUNK_SIZE,
) -> ArtifactManifest:
    external = SourceScanner().scan(model_directory)
    imported = import_external_model(external)
    return ArtifactBuilder(
        max_shard_size=max_shard_size,
        chunk_size=chunk_size,
    ).build(imported, output_directory)


class ArtifactBuilder:
    def __init__(
        self,
        *,
        max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
        chunk_size: int = DEFAULT_COPY_CHUNK_SIZE,
    ) -> None:
        self._weight_writer = SafeTensorsArtifactWriter(
            max_shard_size=max_shard_size,
            chunk_size=chunk_size,
        )
        self._chunk_size = chunk_size

    def build(
        self,
        model: ImportedModel,
        output_directory: Path,
    ) -> ArtifactManifest:
        target = self._prepare_target(output_directory)
        try:
            temporary = Path(
                tempfile.mkdtemp(
                    prefix=f".{target.name}.tmp-",
                    dir=target.parent,
                )
            )
        except OSError as error:
            raise ConversionError(
                f"{target.parent}: cannot create temporary artifact directory: {error}"
            ) from error
        try:
            manifest = self._write_artifact(model, temporary)
            from ocat.converter.validator import ArtifactValidator

            ArtifactValidator(chunk_size=self._chunk_size).validate(temporary)
            self._ensure_output_parent(target.parent)
            if os.path.lexists(target):
                raise ConversionError(f"{target}: output path already exists")
            os.rename(temporary, target)
            return manifest
        except BaseException as error:
            shutil.rmtree(temporary, ignore_errors=True)
            if isinstance(error, OSError):
                raise ConversionError(
                    f"{target}: cannot publish artifact: {error}"
                ) from error
            raise

    def _prepare_target(self, output_directory: Path) -> Path:
        raw = output_directory.expanduser()
        if not raw.is_absolute():
            raw = Path.cwd() / raw
        normalized = Path(os.path.abspath(raw))
        if os.path.normcase(os.fspath(normalized)) != os.path.normcase(os.fspath(raw)):
            raise ConversionError(
                f"{output_directory}: output path must not contain traversal"
            )
        if normalized.name in {"", ".", ".."}:
            raise ConversionError(
                f"{output_directory}: output directory name is invalid"
            )
        try:
            self._ensure_output_parent(normalized.parent)
        except OSError as error:
            raise ConversionError(
                f"{output_directory}: cannot prepare output parent: {error}"
            ) from error
        target = normalized
        if os.path.lexists(target):
            raise ConversionError(f"{target}: output path already exists")
        return target

    def _ensure_output_parent(self, parent: Path) -> None:
        for candidate in reversed((parent, *parent.parents)):
            if os.path.lexists(candidate):
                if _is_link_like(candidate):
                    raise ConversionError(
                        f"{candidate}: symbolic links are not allowed "
                        "in the output path"
                    )
                if not candidate.is_dir():
                    raise ConversionError(
                        f"{candidate}: output path parent is not a directory"
                    )
                continue
            candidate.mkdir()

    def _write_artifact(
        self,
        model: ImportedModel,
        root: Path,
    ) -> ArtifactManifest:
        records: list[ArtifactFile] = []
        records.append(
            self._write_bytes(
                root,
                "model.json",
                model.model_spec.to_json().encode("utf-8"),
            )
        )
        records.append(
            self._write_bytes(
                root,
                "quant.json",
                QuantizationSpec().to_json().encode("utf-8"),
            )
        )
        generation_config_file: str | None = None
        if model.source.metadata.generation_config is not None:
            generation_config_file = "generation_config.json"
            records.append(
                self._write_bytes(
                    root,
                    generation_config_file,
                    _canonical_json_bytes(model.source.metadata.generation_config),
                )
            )
        tokenizer_paths = self._copy_tokenizer_files(model, root)
        records.extend(tokenizer_paths)
        written_weights = self._weight_writer.write(model, root)
        records.extend(written_weights.file_records)
        records.append(
            self._write_bytes(
                root,
                "tensors.index.json",
                written_weights.tensor_index.to_json().encode("utf-8"),
            )
        )
        reference, revision = _source_identity(model)
        manifest = ArtifactManifest(
            source=SourceModel(
                reference=reference,
                revision=revision,
                model_type=model.source.metadata.model_type or "qwen3",
                architectures=model.source.metadata.architectures,
            ),
            weight_files=written_weights.weight_files,
            files=tuple(records),
            tokenizer_directory=("tokenizer" if tokenizer_paths else None),
            generation_config_file=generation_config_file,
        )
        self._write_unrecorded_bytes(
            root,
            "manifest.json",
            manifest.to_json().encode("utf-8"),
        )
        return manifest

    def _copy_tokenizer_files(
        self,
        model: ImportedModel,
        root: Path,
    ) -> list[ArtifactFile]:
        destinations: dict[str, str] = {}
        records: list[ArtifactFile] = []
        for source_relative in model.source.metadata.tokenizer_files:
            suffix = source_relative
            if suffix.startswith("tokenizer/"):
                suffix = suffix[len("tokenizer/") :]
            destination = f"tokenizer/{suffix}"
            destination_key = portable_artifact_path_key(destination)
            previous = destinations.get(destination_key)
            if previous is not None:
                raise ConversionError(
                    f"tokenizer destinations {previous!r} and "
                    f"{destination!r} are ambiguous"
                )
            destinations[destination_key] = destination
            source = model.source.root.joinpath(*PurePosixPath(source_relative).parts)
            fingerprint = model.source.metadata.tokenizer_file_fingerprints[
                source_relative
            ]
            records.append(
                self._copy_file(
                    root,
                    destination,
                    source,
                    fingerprint,
                )
            )
        return records

    def _copy_file(
        self,
        root: Path,
        relative_path: str,
        source: Path,
        fingerprint: SourcePathFingerprint,
    ) -> ArtifactFile:
        destination = root.joinpath(*PurePosixPath(relative_path).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size_bytes = 0
        try:
            resolved_before = source.resolve(strict=True)
            if not fingerprint.matches_resolved_path(resolved_before):
                raise ConversionError(
                    f"{source}: tokenizer source target changed after scan"
                )
            with source.open("rb") as input_stream, destination.open("xb") as output:
                before = os.fstat(input_stream.fileno())
                if not stat.S_ISREG(before.st_mode) or not fingerprint.matches_stat(
                    before
                ):
                    raise ConversionError(
                        f"{source}: tokenizer source file changed after scan"
                    )
                resolved_open = source.resolve(strict=True)
                if not fingerprint.matches_resolved_path(resolved_open):
                    raise ConversionError(
                        f"{source}: tokenizer source target changed after scan"
                    )
                landing = os.stat(resolved_open, follow_symlinks=False)
                if not fingerprint.matches_stat(landing):
                    raise ConversionError(
                        f"{source}: tokenizer source file changed after scan"
                    )
                while True:
                    chunk = input_stream.read(self._chunk_size)
                    if not chunk:
                        break
                    written = output.write(chunk)
                    if written != len(chunk):
                        raise ConversionError(
                            f"{destination}: short write while copying tokenizer"
                        )
                    digest.update(chunk)
                    size_bytes += len(chunk)
                output.flush()
                os.fsync(output.fileno())
                after = os.fstat(input_stream.fileno())
                if not fingerprint.matches_stat(after):
                    raise ConversionError(
                        f"{source}: tokenizer source file changed during conversion"
                    )
            resolved_after = source.resolve(strict=True)
            if not fingerprint.matches_resolved_path(resolved_after):
                raise ConversionError(
                    f"{source}: tokenizer source target changed during conversion"
                )
            landing_after = os.stat(resolved_after, follow_symlinks=False)
            if not fingerprint.matches_stat(landing_after):
                raise ConversionError(
                    f"{source}: tokenizer source file changed during conversion"
                )
        except ConversionError:
            raise
        except OSError as error:
            raise ConversionError(
                f"{source}: cannot copy tokenizer file: {error}"
            ) from error
        return ArtifactFile(
            path=relative_path,
            size_bytes=size_bytes,
            sha256=digest.hexdigest(),
        )

    def _write_bytes(
        self,
        root: Path,
        relative_path: str,
        data: bytes,
    ) -> ArtifactFile:
        self._write_unrecorded_bytes(root, relative_path, data)
        return ArtifactFile(
            path=relative_path,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )

    def _write_unrecorded_bytes(
        self,
        root: Path,
        relative_path: str,
        data: bytes,
    ) -> None:
        path = root.joinpath(*PurePosixPath(relative_path).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as output:
                written = output.write(data)
                if written != len(data):
                    raise ConversionError(f"{path}: short write")
                output.flush()
                os.fsync(output.fileno())
        except ConversionError:
            raise
        except OSError as error:
            raise ConversionError(
                f"{path}: cannot write artifact file: {error}"
            ) from error


def parse_size(value: str) -> int:
    normalized = value.strip()
    units = {
        "": 1,
        "B": 1,
        "KiB": 1024,
        "MiB": 1024 * 1024,
        "GiB": 1024 * 1024 * 1024,
    }
    for suffix in ("GiB", "MiB", "KiB", "B"):
        if normalized.endswith(suffix):
            number = normalized[: -len(suffix)]
            multiplier = units[suffix]
            break
    else:
        number = normalized
        multiplier = 1
    if not number.isdecimal():
        raise ValueError("expected a positive integer with B, KiB, MiB, or GiB")
    size = int(number) * multiplier
    if size <= 0:
        raise ValueError("size must be positive")
    return size


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            _plain_json(value),
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain_json(item) for item in value]
    return value


def _source_identity(model: ImportedModel) -> tuple[str, str | None]:
    root = model.source.root
    if root.parent.name == "snapshots":
        repository = root.parent.parent.name
        if repository.startswith("models--"):
            reference = repository[len("models--") :].replace("--", "/")
            return reference, root.name
    configured = model.source.metadata.config.get("_name_or_path")
    if (
        isinstance(configured, str)
        and configured
        and not Path(configured).is_absolute()
    ):
        reference = configured
    else:
        reference = root.name
    revision = model.source.metadata.config.get("_commit_hash")
    if not isinstance(revision, str) or not revision:
        revision = None
    return reference, revision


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
