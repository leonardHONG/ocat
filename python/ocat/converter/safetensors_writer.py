from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from ocat.converter.errors import ConversionError
from ocat.converter.importer import ImportedModel
from ocat.converter.schema import (
    ArtifactFile,
    DataType,
    TensorDescriptor,
    TensorIndex,
)
from ocat.converter.schema.versions import TENSOR_INDEX_SCHEMA_VERSION
from ocat.converter.source import SourceScanError, parse_safetensors_header
from ocat.converter.transform import TransformNode


@dataclass(frozen=True)
class WrittenWeights:
    tensor_index: TensorIndex
    weight_files: tuple[str, ...]
    file_records: tuple[ArtifactFile, ...]


class SafeTensorsArtifactWriter:
    def __init__(
        self,
        *,
        max_shard_size: int,
        chunk_size: int = 8 * 1024 * 1024,
    ) -> None:
        if (
            isinstance(max_shard_size, bool)
            or not isinstance(max_shard_size, int)
            or max_shard_size <= 0
        ):
            raise ConversionError("max_shard_size must be a positive integer")
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size <= 0
        ):
            raise ConversionError("chunk_size must be a positive integer")
        self._max_shard_size = max_shard_size
        self._chunk_size = chunk_size

    def write(self, model: ImportedModel, artifact_root: Path) -> WrittenWeights:
        shards = self._partition(model.transform_plan.physical_nodes)
        shard_paths = self._shard_paths(len(shards))
        descriptors: dict[str, TensorDescriptor] = {}
        file_records: list[ArtifactFile] = []
        for shard_nodes, relative_path in zip(
            shards,
            shard_paths,
            strict=True,
        ):
            path = artifact_root.joinpath(*PurePosixPath(relative_path).parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            tensor_hashes, file_record = self._write_shard(
                model,
                path,
                relative_path,
                shard_nodes,
            )
            file_records.append(file_record)
            for node in shard_nodes:
                descriptors[node.output] = TensorDescriptor(
                    role=node.role,
                    layer=node.layer,
                    dtype=node.dtype,
                    shape=node.shape,
                    layout=node.layout,
                    storage_file=relative_path,
                    storage_key=node.output,
                    sha256=tensor_hashes[node.output],
                )
        for node in model.transform_plan.aliases:
            descriptors[node.output] = TensorDescriptor(
                role=node.role,
                layer=node.layer,
                dtype=node.dtype,
                shape=node.shape,
                layout=node.layout,
                alias_of=node.alias_of,
            )
        return WrittenWeights(
            tensor_index=TensorIndex(tensors=descriptors),
            weight_files=shard_paths,
            file_records=tuple(file_records),
        )

    def _partition(
        self,
        nodes: tuple[TransformNode, ...],
    ) -> tuple[tuple[TransformNode, ...], ...]:
        shards: list[tuple[TransformNode, ...]] = []
        current: list[TransformNode] = []
        current_size = 0
        for node in nodes:
            if current and current_size + node.size_bytes > self._max_shard_size:
                shards.append(tuple(current))
                current = []
                current_size = 0
            current.append(node)
            current_size += node.size_bytes
        if current:
            shards.append(tuple(current))
        if not shards:
            raise ConversionError("transform plan has no physical tensors")
        return tuple(shards)

    def _shard_paths(self, count: int) -> tuple[str, ...]:
        if count == 1:
            return ("weights/model.safetensors",)
        return tuple(
            f"weights/model-{index:05d}-of-{count:05d}.safetensors"
            for index in range(1, count + 1)
        )

    def _write_shard(
        self,
        model: ImportedModel,
        path: Path,
        relative_path: str,
        nodes: tuple[TransformNode, ...],
    ) -> tuple[dict[str, str], ArtifactFile]:
        ordered_nodes = tuple(sorted(nodes, key=lambda node: node.output))
        header = self._encode_header(ordered_nodes)
        file_hash = hashlib.sha256()
        tensor_hashes: dict[str, str] = {}
        try:
            with path.open("xb") as output:
                self._write_file_bytes(
                    output,
                    struct.pack("<Q", len(header)),
                    file_hash,
                )
                self._write_file_bytes(output, header, file_hash)
                for node in ordered_nodes:
                    tensor_hash = hashlib.sha256()
                    written = 0
                    for source_name in node.inputs:
                        written += self._copy_source_tensor(
                            model,
                            source_name,
                            output,
                            file_hash,
                            tensor_hash,
                        )
                    if written != node.size_bytes:
                        raise ConversionError(
                            f"{node.output}: wrote {written} bytes, "
                            f"expected {node.size_bytes}"
                        )
                    tensor_hashes[node.output] = tensor_hash.hexdigest()
                output.flush()
                os.fsync(output.fileno())
                size_bytes = output.tell()
        except ConversionError:
            raise
        except OSError as error:
            raise ConversionError(
                f"{path}: cannot write weight shard: {error}"
            ) from error
        return (
            tensor_hashes,
            ArtifactFile(
                path=relative_path,
                size_bytes=size_bytes,
                sha256=file_hash.hexdigest(),
            ),
        )

    def _encode_header(self, nodes: tuple[TransformNode, ...]) -> bytes:
        cursor = 0
        document: dict[str, object] = {
            "__metadata__": {
                "format": "ocat",
                "tensor_index_schema_version": str(TENSOR_INDEX_SCHEMA_VERSION),
            }
        }
        for node in nodes:
            end = cursor + node.size_bytes
            document[node.output] = {
                "data_offsets": [cursor, end],
                "dtype": _safetensors_dtype(node.dtype),
                "shape": list(node.shape),
            }
            cursor = end
        encoded = json.dumps(
            document,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return encoded + b" " * (-len(encoded) % 8)

    def _copy_source_tensor(
        self,
        model: ImportedModel,
        source_name: str,
        output: BinaryIO,
        file_hash: object,
        tensor_hash: object,
    ) -> int:
        source = model.source.metadata.tensors[source_name]
        source_path = model.source.root.joinpath(*PurePosixPath(source.shard).parts)
        fingerprint = model.source.metadata.weight_file_fingerprints[source.shard]
        try:
            with source_path.open("rb") as input_stream:
                before = os.fstat(input_stream.fileno())
                if not fingerprint.matches_stat(before):
                    raise ConversionError(
                        f"{source_path}: source file changed after scan"
                    )
                header = parse_safetensors_header(
                    input_stream,
                    file_size=before.st_size,
                    context=str(source_path),
                )
                if header.header_sha256 != fingerprint.header_sha256:
                    raise ConversionError(
                        f"{source_path}: safetensors header changed after scan"
                    )
                entry = header.tensors.get(source_name)
                if (
                    entry is None
                    or entry.dtype != source.dtype
                    or entry.shape != source.shape
                    or 8 + header.header_size + entry.data_start != source.file_offset
                    or entry.size_bytes != source.size_bytes
                ):
                    raise ConversionError(
                        f"{source_name}: safetensors metadata changed after scan"
                    )
                input_stream.seek(source.file_offset)
                remaining = source.size_bytes
                while remaining:
                    chunk = input_stream.read(min(remaining, self._chunk_size))
                    if not chunk:
                        raise ConversionError(
                            f"{source_name}: source tensor payload is truncated"
                        )
                    self._write_file_bytes(output, chunk, file_hash)
                    tensor_hash.update(chunk)
                    remaining -= len(chunk)
                after = os.fstat(input_stream.fileno())
                if not fingerprint.matches_stat(after):
                    raise ConversionError(
                        f"{source_path}: source file changed during conversion"
                    )
        except ConversionError:
            raise
        except SourceScanError as error:
            raise ConversionError(
                f"{source_path}: safetensors header changed after scan: {error}"
            ) from error
        except OSError as error:
            raise ConversionError(
                f"{source_path}: cannot read source tensor {source_name!r}: {error}"
            ) from error
        return source.size_bytes

    def _write_file_bytes(
        self,
        output: BinaryIO,
        data: bytes,
        file_hash: object,
    ) -> None:
        written = output.write(data)
        if written != len(data):
            raise ConversionError("short write while creating safetensors shard")
        file_hash.update(data)


def _safetensors_dtype(dtype: DataType) -> str:
    values = {
        DataType.F32: "F32",
        DataType.F16: "F16",
        DataType.BF16: "BF16",
        DataType.FP8_E4M3: "F8_E4M3",
        DataType.FP8_E5M2: "F8_E5M2",
        DataType.INT8: "I8",
    }
    try:
        return values[dtype]
    except KeyError as error:
        raise ConversionError(
            f"safetensors output does not support dtype {dtype.value!r}"
        ) from error
