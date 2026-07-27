from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from ocat.converter.schema.errors import SchemaError
from ocat.converter.schema.model_spec import DataType
from ocat.converter.schema.validation import (
    bool_value,
    dump_json,
    enum_value,
    exact_keys,
    int_value,
    load_json,
    object_value,
    optional_string,
    require_version,
)
from ocat.converter.schema.versions import QUANT_SCHEMA_VERSION


class WeightQuantType(str, Enum):
    NONE = "none"
    FP8_E4M3 = "fp8_e4m3"
    INT8 = "int8"
    INT4 = "int4"


class ActivationQuantType(str, Enum):
    NONE = "none"
    FP8_E4M3 = "fp8_e4m3"
    INT8 = "int8"


class KVQuantType(str, Enum):
    NONE = "none"
    FP8_E4M3 = "fp8_e4m3"


@dataclass(frozen=True)
class WeightQuantSpec:
    type: WeightQuantType = WeightQuantType.NONE
    group_size: int | None = None
    scale_dtype: DataType | None = None
    zero_point: bool = False
    layout: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.type, WeightQuantType):
            raise SchemaError("quant.weight_quant.type: expected WeightQuantType")
        if self.group_size is not None:
            int_value(
                self.group_size,
                "quant.weight_quant.group_size",
                minimum=1,
            )
        if self.scale_dtype is not None and not isinstance(
            self.scale_dtype,
            DataType,
        ):
            raise SchemaError("quant.weight_quant.scale_dtype: expected DataType")
        bool_value(self.zero_point, "quant.weight_quant.zero_point")
        optional_string(self.layout, "quant.weight_quant.layout")
        if self.type == WeightQuantType.NONE and any(
            value is not None
            for value in (self.group_size, self.scale_dtype, self.layout)
        ):
            raise SchemaError(
                "quant.weight_quant: type 'none' cannot carry quant metadata"
            )
        if self.type == WeightQuantType.NONE and self.zero_point:
            raise SchemaError("quant.weight_quant: type 'none' cannot use zero_point")
        if self.type != WeightQuantType.NONE:
            if self.scale_dtype is None:
                raise SchemaError(
                    "quant.weight_quant.scale_dtype: required for quantized weights"
                )
            if self.scale_dtype not in {DataType.F32, DataType.F16, DataType.BF16}:
                raise SchemaError(
                    "quant.weight_quant.scale_dtype: expected floating-point dtype"
                )
            if self.layout is None:
                raise SchemaError(
                    "quant.weight_quant.layout: required for quantized weights"
                )
        if self.type == WeightQuantType.INT4 and self.group_size is None:
            raise SchemaError(
                "quant.weight_quant.group_size: required for int4 weights"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_size": self.group_size,
            "layout": self.layout,
            "scale_dtype": (
                self.scale_dtype.value if self.scale_dtype is not None else None
            ),
            "type": self.type.value,
            "zero_point": self.zero_point,
        }

    @classmethod
    def from_dict(cls, value: Any) -> WeightQuantSpec:
        data = object_value(value, "quant.weight_quant")
        keys = {"group_size", "layout", "scale_dtype", "type", "zero_point"}
        exact_keys(data, keys, "quant.weight_quant")
        scale_dtype = data["scale_dtype"]
        return cls(
            type=enum_value(
                WeightQuantType,
                data["type"],
                "quant.weight_quant.type",
            ),
            group_size=(
                None
                if data["group_size"] is None
                else int_value(
                    data["group_size"],
                    "quant.weight_quant.group_size",
                    minimum=1,
                )
            ),
            scale_dtype=(
                None
                if scale_dtype is None
                else enum_value(
                    DataType,
                    scale_dtype,
                    "quant.weight_quant.scale_dtype",
                )
            ),
            zero_point=bool_value(
                data["zero_point"],
                "quant.weight_quant.zero_point",
            ),
            layout=optional_string(
                data["layout"],
                "quant.weight_quant.layout",
            ),
        )


@dataclass(frozen=True)
class ActivationQuantSpec:
    type: ActivationQuantType = ActivationQuantType.NONE

    def __post_init__(self) -> None:
        if not isinstance(self.type, ActivationQuantType):
            raise SchemaError(
                "quant.activation_quant.type: expected ActivationQuantType"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type.value}

    @classmethod
    def from_dict(cls, value: Any) -> ActivationQuantSpec:
        data = object_value(value, "quant.activation_quant")
        exact_keys(data, {"type"}, "quant.activation_quant")
        return cls(
            type=enum_value(
                ActivationQuantType,
                data["type"],
                "quant.activation_quant.type",
            )
        )


@dataclass(frozen=True)
class KVQuantSpec:
    type: KVQuantType = KVQuantType.NONE
    scale_granularity: str | None = None
    scale_dtype: DataType | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.type, KVQuantType):
            raise SchemaError("quant.kv_quant.type: expected KVQuantType")
        optional_string(
            self.scale_granularity,
            "quant.kv_quant.scale_granularity",
        )
        if self.scale_dtype is not None and not isinstance(
            self.scale_dtype,
            DataType,
        ):
            raise SchemaError("quant.kv_quant.scale_dtype: expected DataType")
        if self.type == KVQuantType.NONE and (
            self.scale_granularity is not None or self.scale_dtype is not None
        ):
            raise SchemaError("quant.kv_quant: type 'none' cannot carry quant metadata")
        if self.type == KVQuantType.FP8_E4M3:
            if self.scale_granularity != "per_block_per_kv_head":
                raise SchemaError(
                    "quant.kv_quant.scale_granularity: expected 'per_block_per_kv_head'"
                )
            if self.scale_dtype != DataType.F32:
                raise SchemaError("quant.kv_quant.scale_dtype: expected 'f32'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale_dtype": (
                self.scale_dtype.value if self.scale_dtype is not None else None
            ),
            "scale_granularity": self.scale_granularity,
            "type": self.type.value,
        }

    @classmethod
    def from_dict(cls, value: Any) -> KVQuantSpec:
        data = object_value(value, "quant.kv_quant")
        keys = {"scale_dtype", "scale_granularity", "type"}
        exact_keys(data, keys, "quant.kv_quant")
        scale_dtype = data["scale_dtype"]
        return cls(
            type=enum_value(
                KVQuantType,
                data["type"],
                "quant.kv_quant.type",
            ),
            scale_granularity=optional_string(
                data["scale_granularity"],
                "quant.kv_quant.scale_granularity",
            ),
            scale_dtype=(
                None
                if scale_dtype is None
                else enum_value(
                    DataType,
                    scale_dtype,
                    "quant.kv_quant.scale_dtype",
                )
            ),
        )


@dataclass(frozen=True)
class QuantizationSpec:
    weight_quant: WeightQuantSpec = WeightQuantSpec()
    activation_quant: ActivationQuantSpec = ActivationQuantSpec()
    kv_quant: KVQuantSpec = KVQuantSpec()

    def __post_init__(self) -> None:
        if not isinstance(self.weight_quant, WeightQuantSpec):
            raise SchemaError("quant.weight_quant: expected WeightQuantSpec")
        if not isinstance(self.activation_quant, ActivationQuantSpec):
            raise SchemaError("quant.activation_quant: expected ActivationQuantSpec")
        if not isinstance(self.kv_quant, KVQuantSpec):
            raise SchemaError("quant.kv_quant: expected KVQuantSpec")

    def to_dict(self) -> dict[str, Any]:
        return {
            "activation_quant": self.activation_quant.to_dict(),
            "format_version": QUANT_SCHEMA_VERSION,
            "kv_quant": self.kv_quant.to_dict(),
            "weight_quant": self.weight_quant.to_dict(),
        }

    def to_json(self) -> str:
        return dump_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Any) -> QuantizationSpec:
        data = object_value(value, "quant")
        keys = {
            "activation_quant",
            "format_version",
            "kv_quant",
            "weight_quant",
        }
        exact_keys(data, keys, "quant")
        require_version(
            data["format_version"],
            QUANT_SCHEMA_VERSION,
            "quant.format_version",
        )
        return cls(
            weight_quant=WeightQuantSpec.from_dict(data["weight_quant"]),
            activation_quant=ActivationQuantSpec.from_dict(data["activation_quant"]),
            kv_quant=KVQuantSpec.from_dict(data["kv_quant"]),
        )

    @classmethod
    def from_json(cls, text: str) -> QuantizationSpec:
        return cls.from_dict(load_json(text, "quant"))
