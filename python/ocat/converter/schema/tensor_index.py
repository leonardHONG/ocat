from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

from ocat.converter.schema.errors import SchemaError
from ocat.converter.schema.model_spec import DataType
from ocat.converter.schema.validation import (
    dump_json,
    enum_value,
    exact_keys,
    int_value,
    load_json,
    object_value,
    reject_portable_path_collisions,
    relative_artifact_path,
    require_version,
    string_value,
)
from ocat.converter.schema.versions import TENSOR_INDEX_SCHEMA_VERSION


class TensorRole(str, Enum):
    TOKEN_EMBEDDING = "token_embedding"
    INPUT_NORM = "input_norm"
    QKV = "qkv"
    QKV_BIAS = "qkv_bias"
    Q_NORM = "q_norm"
    K_NORM = "k_norm"
    O_PROJ = "o_proj"
    POST_ATTENTION_NORM = "post_attention_norm"
    GATE_UP = "gate_up"
    DOWN = "down"
    FINAL_NORM = "final_norm"
    LM_HEAD = "lm_head"


class TensorLayout(str, Enum):
    ROW_MAJOR = "row_major"
    COLUMN_MAJOR = "column_major"
    FUSED_QKV_ROW_MAJOR = "fused_qkv_row_major"
    FUSED_GATE_UP_ROW_MAJOR = "fused_gate_up_row_major"


_LAYER_ROLES = {
    TensorRole.INPUT_NORM,
    TensorRole.QKV,
    TensorRole.QKV_BIAS,
    TensorRole.Q_NORM,
    TensorRole.K_NORM,
    TensorRole.O_PROJ,
    TensorRole.POST_ATTENTION_NORM,
    TensorRole.GATE_UP,
    TensorRole.DOWN,
}


@dataclass(frozen=True)
class TensorDescriptor:
    role: TensorRole
    dtype: DataType
    shape: tuple[int, ...]
    layout: TensorLayout
    layer: int | None = None
    alias_of: str | None = None
    storage_file: str | None = None
    storage_key: str | None = None
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, TensorRole):
            raise SchemaError("tensor.role: expected TensorRole")
        if not isinstance(self.dtype, DataType):
            raise SchemaError("tensor.dtype: expected DataType")
        if not isinstance(self.shape, tuple) or not self.shape:
            raise SchemaError("tensor.shape: expected non-empty tuple")
        for index, dimension in enumerate(self.shape):
            int_value(dimension, f"tensor.shape[{index}]", minimum=1)
        if not isinstance(self.layout, TensorLayout):
            raise SchemaError("tensor.layout: expected TensorLayout")
        if self.role in _LAYER_ROLES:
            if self.layer is None:
                raise SchemaError(
                    f"tensor.layer: required for role {self.role.value!r}"
                )
            int_value(self.layer, "tensor.layer", minimum=0)
        elif self.layer is not None:
            raise SchemaError(f"tensor.layer: forbidden for role {self.role.value!r}")
        if self.alias_of is None:
            path = relative_artifact_path(
                self.storage_file,
                "tensor.storage_file",
            )
            if not path.endswith(".safetensors"):
                raise SchemaError("tensor.storage_file: expected .safetensors file")
            string_value(self.storage_key, "tensor.storage_key")
            if not isinstance(self.sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}",
                self.sha256,
            ):
                raise SchemaError("tensor.sha256: expected lowercase SHA-256 digest")
        else:
            string_value(self.alias_of, "tensor.alias_of")
            if any(
                value is not None
                for value in (self.storage_file, self.storage_key, self.sha256)
            ):
                raise SchemaError(
                    "tensor alias cannot carry storage_file, storage_key, or sha256"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias_of": self.alias_of,
            "dtype": self.dtype.value,
            "layer": self.layer,
            "layout": self.layout.value,
            "role": self.role.value,
            "sha256": self.sha256,
            "shape": list(self.shape),
            "storage_file": self.storage_file,
            "storage_key": self.storage_key,
        }

    @classmethod
    def from_dict(cls, value: Any, field: str) -> TensorDescriptor:
        data = object_value(value, field)
        keys = {
            "alias_of",
            "dtype",
            "layer",
            "layout",
            "role",
            "sha256",
            "shape",
            "storage_file",
            "storage_key",
        }
        exact_keys(data, keys, field)
        shape_value = data["shape"]
        if not isinstance(shape_value, list):
            raise SchemaError(f"{field}.shape: expected array")
        layer_value = data["layer"]
        if layer_value is not None:
            layer_value = int_value(layer_value, f"{field}.layer", minimum=0)
        storage_file = data["storage_file"]
        if storage_file is not None:
            storage_file = relative_artifact_path(
                storage_file,
                f"{field}.storage_file",
            )
        storage_key = data["storage_key"]
        if storage_key is not None:
            storage_key = string_value(storage_key, f"{field}.storage_key")
        return cls(
            role=enum_value(TensorRole, data["role"], f"{field}.role"),
            storage_file=storage_file,
            storage_key=storage_key,
            dtype=enum_value(DataType, data["dtype"], f"{field}.dtype"),
            shape=tuple(
                int_value(item, f"{field}.shape[{index}]", minimum=1)
                for index, item in enumerate(shape_value)
            ),
            layout=enum_value(
                TensorLayout,
                data["layout"],
                f"{field}.layout",
            ),
            layer=layer_value,
            alias_of=(
                None
                if data["alias_of"] is None
                else string_value(data["alias_of"], f"{field}.alias_of")
            ),
            sha256=(
                None
                if data["sha256"] is None
                else string_value(data["sha256"], f"{field}.sha256")
            ),
        )


@dataclass(frozen=True)
class TensorIndex:
    tensors: Mapping[str, TensorDescriptor]

    def __post_init__(self) -> None:
        if not isinstance(self.tensors, Mapping) or not self.tensors:
            raise SchemaError("tensor_index.tensors: expected non-empty object")
        copied: dict[str, TensorDescriptor] = {}
        semantic_keys: dict[tuple[TensorRole, int | None], str] = {}
        for name, descriptor in self.tensors.items():
            string_value(name, "tensor_index tensor name")
            if not isinstance(descriptor, TensorDescriptor):
                raise SchemaError(
                    f"tensor_index.tensors[{name!r}]: expected TensorDescriptor"
                )
            semantic_key = (descriptor.role, descriptor.layer)
            previous = semantic_keys.get(semantic_key)
            if previous is not None:
                raise SchemaError(
                    f"tensor_index.tensors: {name!r} and {previous!r} "
                    "have the same role and layer"
                )
            semantic_keys[semantic_key] = name
            copied[name] = descriptor
        reject_portable_path_collisions(
            (
                descriptor.storage_file
                for descriptor in copied.values()
                if descriptor.storage_file is not None
            ),
            "tensor_index storage files",
        )
        for name, descriptor in copied.items():
            if descriptor.alias_of is None:
                continue
            target = copied.get(descriptor.alias_of)
            if target is None:
                raise SchemaError(
                    f"tensor_index.tensors[{name!r}].alias_of: target does not exist"
                )
            if target.alias_of is not None:
                raise SchemaError(
                    f"tensor_index.tensors[{name!r}].alias_of: "
                    "target must be a physical tensor"
                )
            if (
                descriptor.dtype != target.dtype
                or descriptor.shape != target.shape
                or descriptor.layout != target.layout
            ):
                raise SchemaError(
                    f"tensor_index.tensors[{name!r}].alias_of: "
                    "dtype, shape, and layout must match target"
                )
        object.__setattr__(self, "tensors", MappingProxyType(copied))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TENSOR_INDEX_SCHEMA_VERSION,
            "tensors": {
                name: descriptor.to_dict()
                for name, descriptor in sorted(self.tensors.items())
            },
        }

    def to_json(self) -> str:
        return dump_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Any) -> TensorIndex:
        data = object_value(value, "tensor_index")
        exact_keys(
            data,
            {"schema_version", "tensors"},
            "tensor_index",
        )
        require_version(
            data["schema_version"],
            TENSOR_INDEX_SCHEMA_VERSION,
            "tensor_index.schema_version",
        )
        tensor_values = object_value(
            data["tensors"],
            "tensor_index.tensors",
        )
        return cls(
            tensors={
                string_value(name, "tensor_index tensor name"): (
                    TensorDescriptor.from_dict(
                        descriptor,
                        f"tensor_index.tensors[{name!r}]",
                    )
                )
                for name, descriptor in tensor_values.items()
            }
        )

    @classmethod
    def from_json(cls, text: str) -> TensorIndex:
        return cls.from_dict(load_json(text, "tensor_index"))
