from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from ocat.converter.schema.errors import SchemaError
from ocat.converter.schema.validation import (
    bool_value,
    dump_json,
    enum_value,
    exact_keys,
    float_value,
    int_value,
    load_json,
    object_value,
    require_version,
    string_value,
)
from ocat.converter.schema.versions import MODEL_SCHEMA_VERSION


class DataType(str, Enum):
    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    INT8 = "int8"
    INT4 = "int4"


class NormType(str, Enum):
    RMS_NORM = "rms_norm"
    LAYER_NORM = "layer_norm"


class ActivationType(str, Enum):
    SILU = "silu"
    GELU = "gelu"
    RELU_SQUARED = "relu_squared"


class RopeScalingType(str, Enum):
    NONE = "none"
    LINEAR = "linear"
    DYNAMIC_NTK = "dynamic_ntk"
    LLAMA3 = "llama3"
    YARN = "yarn"


@dataclass(frozen=True)
class RopeSpec:
    theta: float = 10000.0
    scaling_type: RopeScalingType = RopeScalingType.NONE
    factor: float = 1.0
    low_freq_factor: float = 0.0
    high_freq_factor: float = 0.0
    original_max_position_embeddings: int = 0

    def __post_init__(self) -> None:
        float_value(self.theta, "rope.theta", strictly_positive=True)
        if not isinstance(self.scaling_type, RopeScalingType):
            raise SchemaError("rope.scaling_type: expected RopeScalingType")
        float_value(self.factor, "rope.factor", strictly_positive=True)
        float_value(self.low_freq_factor, "rope.low_freq_factor", minimum=0.0)
        float_value(self.high_freq_factor, "rope.high_freq_factor", minimum=0.0)
        int_value(
            self.original_max_position_embeddings,
            "rope.original_max_position_embeddings",
            minimum=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor,
            "high_freq_factor": self.high_freq_factor,
            "low_freq_factor": self.low_freq_factor,
            "original_max_position_embeddings": (self.original_max_position_embeddings),
            "scaling_type": self.scaling_type.value,
            "theta": self.theta,
        }

    @classmethod
    def from_dict(cls, value: Any) -> RopeSpec:
        data = object_value(value, "model.rope")
        keys = {
            "factor",
            "high_freq_factor",
            "low_freq_factor",
            "original_max_position_embeddings",
            "scaling_type",
            "theta",
        }
        exact_keys(data, keys, "model.rope")
        return cls(
            theta=float_value(data["theta"], "model.rope.theta"),
            scaling_type=enum_value(
                RopeScalingType,
                data["scaling_type"],
                "model.rope.scaling_type",
            ),
            factor=float_value(data["factor"], "model.rope.factor"),
            low_freq_factor=float_value(
                data["low_freq_factor"],
                "model.rope.low_freq_factor",
            ),
            high_freq_factor=float_value(
                data["high_freq_factor"],
                "model.rope.high_freq_factor",
            ),
            original_max_position_embeddings=int_value(
                data["original_max_position_embeddings"],
                "model.rope.original_max_position_embeddings",
            ),
        )


@dataclass(frozen=True)
class ModelSpec:
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    max_position_embeddings: int
    norm_type: NormType
    activation: ActivationType
    rms_norm_eps: float
    rope: RopeSpec
    tied_embeddings: bool
    qkv_bias: bool
    qk_norm: bool
    weight_dtype: DataType
    activation_dtype: DataType
    kv_dtype: DataType

    def __post_init__(self) -> None:
        positive_ints = {
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "num_attention_heads": self.num_attention_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_position_embeddings,
        }
        for name, value in positive_ints.items():
            int_value(value, f"model.{name}", minimum=1)
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise SchemaError(
                "model.num_attention_heads must be divisible by model.num_kv_heads"
            )
        if not isinstance(self.norm_type, NormType):
            raise SchemaError("model.norm_type: expected NormType")
        if not isinstance(self.activation, ActivationType):
            raise SchemaError("model.activation: expected ActivationType")
        float_value(
            self.rms_norm_eps,
            "model.rms_norm_eps",
            strictly_positive=True,
        )
        if not isinstance(self.rope, RopeSpec):
            raise SchemaError("model.rope: expected RopeSpec")
        bool_value(self.tied_embeddings, "model.tied_embeddings")
        bool_value(self.qkv_bias, "model.qkv_bias")
        bool_value(self.qk_norm, "model.qk_norm")
        for name, value in {
            "weight_dtype": self.weight_dtype,
            "activation_dtype": self.activation_dtype,
            "kv_dtype": self.kv_dtype,
        }.items():
            if not isinstance(value, DataType):
                raise SchemaError(f"model.{name}: expected DataType")

    def to_dict(self) -> dict[str, Any]:
        return {
            "activation": self.activation.value,
            "activation_dtype": self.activation_dtype.value,
            "head_dim": self.head_dim,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "kv_dtype": self.kv_dtype.value,
            "max_position_embeddings": self.max_position_embeddings,
            "model_kind": "dense_decoder",
            "norm_type": self.norm_type.value,
            "num_attention_heads": self.num_attention_heads,
            "num_kv_heads": self.num_kv_heads,
            "num_layers": self.num_layers,
            "qk_norm": self.qk_norm,
            "qkv_bias": self.qkv_bias,
            "rms_norm_eps": self.rms_norm_eps,
            "rope": self.rope.to_dict(),
            "schema_version": MODEL_SCHEMA_VERSION,
            "tied_embeddings": self.tied_embeddings,
            "vocab_size": self.vocab_size,
            "weight_dtype": self.weight_dtype.value,
        }

    def to_json(self) -> str:
        return dump_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Any) -> ModelSpec:
        data = object_value(value, "model")
        keys = {
            "activation",
            "activation_dtype",
            "head_dim",
            "hidden_size",
            "intermediate_size",
            "kv_dtype",
            "max_position_embeddings",
            "model_kind",
            "norm_type",
            "num_attention_heads",
            "num_kv_heads",
            "num_layers",
            "qk_norm",
            "qkv_bias",
            "rms_norm_eps",
            "rope",
            "schema_version",
            "tied_embeddings",
            "vocab_size",
            "weight_dtype",
        }
        exact_keys(data, keys, "model")
        require_version(
            data["schema_version"],
            MODEL_SCHEMA_VERSION,
            "model.schema_version",
        )
        model_kind = string_value(data["model_kind"], "model.model_kind")
        if model_kind != "dense_decoder":
            raise SchemaError(
                f"model.model_kind: unsupported model kind {model_kind!r}"
            )
        return cls(
            num_layers=int_value(data["num_layers"], "model.num_layers"),
            hidden_size=int_value(data["hidden_size"], "model.hidden_size"),
            intermediate_size=int_value(
                data["intermediate_size"],
                "model.intermediate_size",
            ),
            vocab_size=int_value(data["vocab_size"], "model.vocab_size"),
            num_attention_heads=int_value(
                data["num_attention_heads"],
                "model.num_attention_heads",
            ),
            num_kv_heads=int_value(
                data["num_kv_heads"],
                "model.num_kv_heads",
            ),
            head_dim=int_value(data["head_dim"], "model.head_dim"),
            max_position_embeddings=int_value(
                data["max_position_embeddings"],
                "model.max_position_embeddings",
            ),
            norm_type=enum_value(
                NormType,
                data["norm_type"],
                "model.norm_type",
            ),
            activation=enum_value(
                ActivationType,
                data["activation"],
                "model.activation",
            ),
            rms_norm_eps=float_value(
                data["rms_norm_eps"],
                "model.rms_norm_eps",
            ),
            rope=RopeSpec.from_dict(data["rope"]),
            tied_embeddings=bool_value(
                data["tied_embeddings"],
                "model.tied_embeddings",
            ),
            qkv_bias=bool_value(data["qkv_bias"], "model.qkv_bias"),
            qk_norm=bool_value(data["qk_norm"], "model.qk_norm"),
            weight_dtype=enum_value(
                DataType,
                data["weight_dtype"],
                "model.weight_dtype",
            ),
            activation_dtype=enum_value(
                DataType,
                data["activation_dtype"],
                "model.activation_dtype",
            ),
            kv_dtype=enum_value(
                DataType,
                data["kv_dtype"],
                "model.kv_dtype",
            ),
        )

    @classmethod
    def from_json(cls, text: str) -> ModelSpec:
        return cls.from_dict(load_json(text, "model"))
