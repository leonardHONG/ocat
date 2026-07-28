from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ocat.converter.schema.errors import SchemaError
from ocat.converter.schema.validation import (
    dump_json,
    exact_keys,
    int_value,
    load_json,
    object_value,
    optional_artifact_path,
    optional_string,
    portable_artifact_path_key,
    reject_portable_path_collisions,
    relative_artifact_path,
    require_version,
    string_tuple,
    string_value,
)
from ocat.converter.schema.versions import (
    ARTIFACT_FORMAT_VERSION,
    MODEL_SCHEMA_VERSION,
    QUANT_SCHEMA_VERSION,
    TENSOR_INDEX_SCHEMA_VERSION,
)


@dataclass(frozen=True)
class ArtifactFile:
    path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        relative_artifact_path(self.path, "manifest.files.path")
        if portable_artifact_path_key(self.path) == portable_artifact_path_key(
            "manifest.json"
        ):
            raise SchemaError("manifest.files.path: manifest cannot hash itself")
        int_value(self.size_bytes, "manifest.files.size_bytes", minimum=0)
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise SchemaError(
                "manifest.files.sha256: expected lowercase SHA-256 digest"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, value: Any, field: str) -> ArtifactFile:
        data = object_value(value, field)
        exact_keys(data, {"path", "sha256", "size_bytes"}, field)
        return cls(
            path=relative_artifact_path(data["path"], f"{field}.path"),
            size_bytes=int_value(
                data["size_bytes"],
                f"{field}.size_bytes",
                minimum=0,
            ),
            sha256=string_value(data["sha256"], f"{field}.sha256"),
        )


@dataclass(frozen=True)
class SourceModel:
    reference: str
    revision: str | None
    model_type: str
    architectures: tuple[str, ...]

    def __post_init__(self) -> None:
        string_value(self.reference, "manifest.source.reference")
        optional_string(self.revision, "manifest.source.revision")
        string_value(self.model_type, "manifest.source.model_type")
        if not isinstance(self.architectures, tuple):
            raise SchemaError("manifest.source.architectures: expected tuple")
        string_tuple(
            self.architectures,
            "manifest.source.architectures",
            allow_empty=True,
        )
        if len(set(self.architectures)) != len(self.architectures):
            raise SchemaError("manifest.source.architectures: duplicate architecture")

    def to_dict(self) -> dict[str, Any]:
        return {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "reference": self.reference,
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, value: Any) -> SourceModel:
        data = object_value(value, "manifest.source")
        keys = {"architectures", "model_type", "reference", "revision"}
        exact_keys(data, keys, "manifest.source")
        return cls(
            reference=string_value(
                data["reference"],
                "manifest.source.reference",
            ),
            revision=optional_string(
                data["revision"],
                "manifest.source.revision",
            ),
            model_type=string_value(
                data["model_type"],
                "manifest.source.model_type",
            ),
            architectures=string_tuple(
                data["architectures"],
                "manifest.source.architectures",
                allow_empty=True,
            ),
        )


@dataclass(frozen=True)
class ArtifactManifest:
    source: SourceModel
    weight_files: tuple[str, ...]
    files: tuple[ArtifactFile, ...]
    model_file: str = "model.json"
    tensor_index_file: str = "tensors.index.json"
    quantization_file: str = "quant.json"
    tokenizer_directory: str | None = "tokenizer"
    generation_config_file: str | None = "generation_config.json"

    def __post_init__(self) -> None:
        if not isinstance(self.source, SourceModel):
            raise SchemaError("manifest.source: expected SourceModel")
        if not isinstance(self.weight_files, tuple):
            raise SchemaError("manifest.weight_files: expected tuple")
        if not self.weight_files:
            raise SchemaError("manifest.weight_files: must not be empty")
        weight_files = tuple(sorted(self.weight_files))
        for index, path in enumerate(weight_files):
            normalized = relative_artifact_path(
                path,
                f"manifest.weight_files[{index}]",
            )
            if not normalized.endswith(".safetensors"):
                raise SchemaError(
                    f"manifest.weight_files[{index}]: expected .safetensors file"
                )
        if len(set(weight_files)) != len(weight_files):
            raise SchemaError("manifest.weight_files: duplicate path")
        reject_portable_path_collisions(weight_files, "manifest.weight_files")
        object.__setattr__(self, "weight_files", weight_files)
        if not isinstance(self.files, tuple) or not self.files:
            raise SchemaError("manifest.files: expected non-empty tuple")
        if any(not isinstance(item, ArtifactFile) for item in self.files):
            raise SchemaError("manifest.files: expected ArtifactFile entries")
        files = tuple(sorted(self.files, key=lambda item: item.path))
        file_paths = [item.path for item in files]
        if len(set(file_paths)) != len(file_paths):
            raise SchemaError("manifest.files: duplicate path")
        reject_portable_path_collisions(file_paths, "manifest.files")
        object.__setattr__(self, "files", files)
        relative_artifact_path(self.model_file, "manifest.model_file")
        relative_artifact_path(
            self.tensor_index_file,
            "manifest.tensor_index_file",
        )
        relative_artifact_path(
            self.quantization_file,
            "manifest.quantization_file",
        )
        optional_artifact_path(
            self.tokenizer_directory,
            "manifest.tokenizer_directory",
        )
        optional_artifact_path(
            self.generation_config_file,
            "manifest.generation_config_file",
        )
        required_files = {
            self.model_file,
            self.tensor_index_file,
            self.quantization_file,
            *weight_files,
        }
        if self.generation_config_file is not None:
            required_files.add(self.generation_config_file)
        missing_files = sorted(required_files - set(file_paths))
        if missing_files:
            raise SchemaError(
                f"manifest.files: missing referenced files {missing_files}"
            )
        if self.tokenizer_directory is not None:
            prefix = f"{self.tokenizer_directory}/"
            if not any(path.startswith(prefix) for path in file_paths):
                raise SchemaError(
                    "manifest.files: tokenizer directory has no file records"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": [item.to_dict() for item in self.files],
            "format": "ocat",
            "format_version": ARTIFACT_FORMAT_VERSION,
            "generation_config_file": self.generation_config_file,
            "model_file": self.model_file,
            "model_schema_version": MODEL_SCHEMA_VERSION,
            "quant_schema_version": QUANT_SCHEMA_VERSION,
            "quantization_file": self.quantization_file,
            "source": self.source.to_dict(),
            "tensor_index_file": self.tensor_index_file,
            "tensor_index_schema_version": TENSOR_INDEX_SCHEMA_VERSION,
            "tokenizer_directory": self.tokenizer_directory,
            "weight_container": "safetensors",
            "weight_files": list(self.weight_files),
        }

    def to_json(self) -> str:
        return dump_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Any) -> ArtifactManifest:
        data = object_value(value, "manifest")
        keys = {
            "format",
            "format_version",
            "files",
            "generation_config_file",
            "model_file",
            "model_schema_version",
            "quant_schema_version",
            "quantization_file",
            "source",
            "tensor_index_file",
            "tensor_index_schema_version",
            "tokenizer_directory",
            "weight_container",
            "weight_files",
        }
        exact_keys(data, keys, "manifest")
        if string_value(data["format"], "manifest.format") != "ocat":
            raise SchemaError("manifest.format: expected 'ocat'")
        if (
            string_value(
                data["weight_container"],
                "manifest.weight_container",
            )
            != "safetensors"
        ):
            raise SchemaError("manifest.weight_container: expected 'safetensors'")
        for key, expected in {
            "format_version": ARTIFACT_FORMAT_VERSION,
            "model_schema_version": MODEL_SCHEMA_VERSION,
            "tensor_index_schema_version": TENSOR_INDEX_SCHEMA_VERSION,
            "quant_schema_version": QUANT_SCHEMA_VERSION,
        }.items():
            require_version(data[key], expected, f"manifest.{key}")
        return cls(
            source=SourceModel.from_dict(data["source"]),
            weight_files=tuple(
                relative_artifact_path(
                    item,
                    f"manifest.weight_files[{index}]",
                )
                for index, item in enumerate(
                    _array_value(
                        data["weight_files"],
                        "manifest.weight_files",
                    )
                )
            ),
            files=tuple(
                ArtifactFile.from_dict(item, f"manifest.files[{index}]")
                for index, item in enumerate(
                    _array_value(data["files"], "manifest.files")
                )
            ),
            model_file=relative_artifact_path(
                data["model_file"],
                "manifest.model_file",
            ),
            tensor_index_file=relative_artifact_path(
                data["tensor_index_file"],
                "manifest.tensor_index_file",
            ),
            quantization_file=relative_artifact_path(
                data["quantization_file"],
                "manifest.quantization_file",
            ),
            tokenizer_directory=optional_artifact_path(
                data["tokenizer_directory"],
                "manifest.tokenizer_directory",
            ),
            generation_config_file=optional_artifact_path(
                data["generation_config_file"],
                "manifest.generation_config_file",
            ),
        )

    @classmethod
    def from_json(cls, text: str) -> ArtifactManifest:
        return cls.from_dict(load_json(text, "manifest"))


def _array_value(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise SchemaError(f"{field}: expected array")
    return value
