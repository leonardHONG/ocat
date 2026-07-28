from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ocat.converter.errors import ConversionError
from ocat.converter.schema import (
    ActivationType,
    DataType,
    ModelSpec,
    NormType,
    RopeScalingType,
    RopeSpec,
    TensorLayout,
    TensorRole,
)
from ocat.converter.source import ExternalModel, SourceTensorMetadata
from ocat.converter.transform import TransformNode, TransformOp, TransformPlan

_MAX_DENSE_DECODER_LAYERS = 4096


@dataclass(frozen=True)
class ImportedModel:
    source: ExternalModel
    model_spec: ModelSpec
    transform_plan: TransformPlan


class Qwen3Importer:
    def supports(self, model: ExternalModel) -> bool:
        return model.metadata.model_type == "qwen3"

    def import_model(self, model: ExternalModel) -> ImportedModel:
        if not self.supports(model):
            raise ConversionError(
                f"unsupported model type {model.metadata.model_type!r}; expected 'qwen3'"
            )
        metadata = model.metadata
        config = metadata.config
        if metadata.has_remote_code:
            raise ConversionError("Qwen3 remote model code is not supported")
        self._validate_architecture(metadata.architectures)
        self._reject_quantization(config)
        self._reject_bias(config)
        self._validate_declared_dtype(config)

        num_layers = _required_int(config, "num_hidden_layers")
        if num_layers > _MAX_DENSE_DECODER_LAYERS:
            raise ConversionError(
                "config.json: num_hidden_layers exceeds the supported limit "
                f"{_MAX_DENSE_DECODER_LAYERS}"
            )
        self._validate_attention_layout(config, num_layers)
        hidden_size = _required_int(config, "hidden_size")
        intermediate_size = _required_int(config, "intermediate_size")
        vocab_size = _required_int(config, "vocab_size")
        num_attention_heads = _required_int(config, "num_attention_heads")
        num_kv_heads = _required_int(config, "num_key_value_heads")
        head_dim = _required_int(config, "head_dim")
        max_position_embeddings = _required_int(
            config,
            "max_position_embeddings",
        )
        if num_attention_heads % num_kv_heads != 0:
            raise ConversionError(
                "config.json: num_attention_heads must be divisible by "
                "num_key_value_heads"
            )
        hidden_act = _required_string(config, "hidden_act")
        if hidden_act not in {"silu", "swiglu"}:
            raise ConversionError(f"config.json: unsupported hidden_act {hidden_act!r}")
        tied_embeddings = _required_bool(config, "tie_word_embeddings")
        rms_norm_eps = _required_number(config, "rms_norm_eps")
        if rms_norm_eps <= 0:
            raise ConversionError("config.json: rms_norm_eps must be positive")
        rope_theta = self._resolve_rope_theta(config)

        model_spec = ModelSpec(
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            vocab_size=vocab_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            norm_type=NormType.RMS_NORM,
            activation=ActivationType.SILU,
            rms_norm_eps=rms_norm_eps,
            rope=RopeSpec(
                theta=rope_theta,
                scaling_type=RopeScalingType.NONE,
            ),
            tied_embeddings=tied_embeddings,
            qkv_bias=False,
            qk_norm=True,
            weight_dtype=DataType.BF16,
            activation_dtype=DataType.BF16,
            kv_dtype=DataType.BF16,
        )
        plan = self._build_transform_plan(model, model_spec)
        unexpected = sorted(set(metadata.tensors) - plan.source_names)
        if unexpected:
            rendered = ", ".join(repr(name) for name in unexpected[:8])
            suffix = "" if len(unexpected) <= 8 else ", ..."
            raise ConversionError(
                f"Qwen3 source contains unconsumed tensors: {rendered}{suffix}"
            )
        return ImportedModel(
            source=model,
            model_spec=model_spec,
            transform_plan=plan,
        )

    def _build_transform_plan(
        self,
        model: ExternalModel,
        spec: ModelSpec,
    ) -> TransformPlan:
        nodes: list[TransformNode] = [
            self._copy(
                model,
                output="token_embedding.weight",
                source="model.embed_tokens.weight",
                role=TensorRole.TOKEN_EMBEDDING,
                shape=(spec.vocab_size, spec.hidden_size),
            )
        ]
        query_width = spec.num_attention_heads * spec.head_dim
        kv_width = spec.num_kv_heads * spec.head_dim
        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            output_prefix = f"layers.{layer}"
            nodes.append(
                self._copy(
                    model,
                    output=f"{output_prefix}.input_norm.weight",
                    source=f"{prefix}.input_layernorm.weight",
                    role=TensorRole.INPUT_NORM,
                    shape=(spec.hidden_size,),
                    layer=layer,
                )
            )
            nodes.append(
                self._concat(
                    model,
                    output=f"{output_prefix}.qkv.weight",
                    sources=(
                        f"{prefix}.self_attn.q_proj.weight",
                        f"{prefix}.self_attn.k_proj.weight",
                        f"{prefix}.self_attn.v_proj.weight",
                    ),
                    source_shapes=(
                        (query_width, spec.hidden_size),
                        (kv_width, spec.hidden_size),
                        (kv_width, spec.hidden_size),
                    ),
                    role=TensorRole.QKV,
                    output_shape=(query_width + 2 * kv_width, spec.hidden_size),
                    layout=TensorLayout.FUSED_QKV_ROW_MAJOR,
                    layer=layer,
                )
            )
            nodes.append(
                self._copy(
                    model,
                    output=f"{output_prefix}.q_norm.weight",
                    source=f"{prefix}.self_attn.q_norm.weight",
                    role=TensorRole.Q_NORM,
                    shape=(spec.head_dim,),
                    layer=layer,
                )
            )
            nodes.append(
                self._copy(
                    model,
                    output=f"{output_prefix}.k_norm.weight",
                    source=f"{prefix}.self_attn.k_norm.weight",
                    role=TensorRole.K_NORM,
                    shape=(spec.head_dim,),
                    layer=layer,
                )
            )
            nodes.append(
                self._copy(
                    model,
                    output=f"{output_prefix}.o_proj.weight",
                    source=f"{prefix}.self_attn.o_proj.weight",
                    role=TensorRole.O_PROJ,
                    shape=(spec.hidden_size, query_width),
                    layer=layer,
                )
            )
            nodes.append(
                self._copy(
                    model,
                    output=f"{output_prefix}.post_attention_norm.weight",
                    source=f"{prefix}.post_attention_layernorm.weight",
                    role=TensorRole.POST_ATTENTION_NORM,
                    shape=(spec.hidden_size,),
                    layer=layer,
                )
            )
            nodes.append(
                self._concat(
                    model,
                    output=f"{output_prefix}.gate_up.weight",
                    sources=(
                        f"{prefix}.mlp.gate_proj.weight",
                        f"{prefix}.mlp.up_proj.weight",
                    ),
                    source_shapes=(
                        (spec.intermediate_size, spec.hidden_size),
                        (spec.intermediate_size, spec.hidden_size),
                    ),
                    role=TensorRole.GATE_UP,
                    output_shape=(2 * spec.intermediate_size, spec.hidden_size),
                    layout=TensorLayout.FUSED_GATE_UP_ROW_MAJOR,
                    layer=layer,
                )
            )
            nodes.append(
                self._copy(
                    model,
                    output=f"{output_prefix}.down.weight",
                    source=f"{prefix}.mlp.down_proj.weight",
                    role=TensorRole.DOWN,
                    shape=(spec.hidden_size, spec.intermediate_size),
                    layer=layer,
                )
            )
        nodes.append(
            self._copy(
                model,
                output="final_norm.weight",
                source="model.norm.weight",
                role=TensorRole.FINAL_NORM,
                shape=(spec.hidden_size,),
            )
        )
        if spec.tied_embeddings:
            nodes.append(
                TransformNode(
                    output="lm_head.weight",
                    op=TransformOp.ALIAS,
                    dtype=DataType.BF16,
                    shape=(spec.vocab_size, spec.hidden_size),
                    role=TensorRole.LM_HEAD,
                    layout=TensorLayout.ROW_MAJOR,
                    alias_of="token_embedding.weight",
                )
            )
        else:
            nodes.append(
                self._copy(
                    model,
                    output="lm_head.weight",
                    source="lm_head.weight",
                    role=TensorRole.LM_HEAD,
                    shape=(spec.vocab_size, spec.hidden_size),
                )
            )
        return TransformPlan(tuple(nodes))

    def _copy(
        self,
        model: ExternalModel,
        *,
        output: str,
        source: str,
        role: TensorRole,
        shape: tuple[int, ...],
        layer: int | None = None,
    ) -> TransformNode:
        self._require_tensor(model, source, shape)
        return TransformNode(
            output=output,
            op=TransformOp.COPY,
            inputs=(source,),
            dtype=DataType.BF16,
            shape=shape,
            role=role,
            layout=TensorLayout.ROW_MAJOR,
            layer=layer,
        )

    def _concat(
        self,
        model: ExternalModel,
        *,
        output: str,
        sources: tuple[str, ...],
        source_shapes: tuple[tuple[int, ...], ...],
        role: TensorRole,
        output_shape: tuple[int, ...],
        layout: TensorLayout,
        layer: int,
    ) -> TransformNode:
        for source, shape in zip(sources, source_shapes, strict=True):
            self._require_tensor(model, source, shape)
        return TransformNode(
            output=output,
            op=TransformOp.CONCAT_AXIS_0,
            inputs=sources,
            dtype=DataType.BF16,
            shape=output_shape,
            role=role,
            layout=layout,
            layer=layer,
        )

    def _require_tensor(
        self,
        model: ExternalModel,
        name: str,
        shape: tuple[int, ...],
    ) -> SourceTensorMetadata:
        tensor = model.metadata.tensors.get(name)
        if tensor is None:
            raise ConversionError(f"Qwen3 source is missing tensor {name!r}")
        if tensor.dtype != "BF16":
            raise ConversionError(
                f"{name}: expected BF16 source tensor, found {tensor.dtype!r}; "
                "dtype conversion is not supported"
            )
        if tensor.shape != shape:
            raise ConversionError(
                f"{name}: expected shape {shape}, found {tensor.shape}"
            )
        expected_bytes = _element_count(shape) * 2
        if tensor.size_bytes != expected_bytes:
            raise ConversionError(
                f"{name}: expected {expected_bytes} bytes, found {tensor.size_bytes}"
            )
        return tensor

    def _validate_architecture(self, architectures: tuple[str, ...]) -> None:
        if architectures and architectures != ("Qwen3ForCausalLM",):
            raise ConversionError(f"unsupported Qwen3 architectures {architectures!r}")

    def _reject_quantization(self, config: Mapping[str, Any]) -> None:
        for key in (
            "quantization_config",
            "compression_config",
            "load_in_4bit",
            "load_in_8bit",
        ):
            value = config.get(key)
            if value not in (None, False):
                raise ConversionError(
                    f"config.json: {key} is not supported; "
                    "quantized sources are rejected"
                )

    def _validate_attention_layout(
        self,
        config: Mapping[str, Any],
        num_layers: int,
    ) -> None:
        use_sliding_window = config.get("use_sliding_window")
        if use_sliding_window is not None and not isinstance(
            use_sliding_window,
            bool,
        ):
            raise ConversionError("config.json: use_sliding_window must be boolean")
        if config.get("sliding_window") not in (None, False):
            raise ConversionError(
                "config.json: sliding-window attention is not supported"
            )
        if use_sliding_window:
            raise ConversionError(
                "config.json: sliding-window attention is not supported"
            )
        layer_types = config.get("layer_types")
        if layer_types is None:
            return
        if not isinstance(layer_types, (list, tuple)):
            raise ConversionError("config.json: layer_types must be an array")
        if len(layer_types) != num_layers:
            raise ConversionError(
                "config.json: layer_types length must equal num_hidden_layers"
            )
        for index, layer_type in enumerate(layer_types):
            if layer_type == "sliding_attention":
                raise ConversionError(
                    f"config.json: layer_types[{index}] uses unsupported "
                    "sliding attention"
                )
            if layer_type != "full_attention":
                raise ConversionError(
                    f"config.json: layer_types[{index}] has unsupported "
                    f"attention type {layer_type!r}"
                )

    def _reject_bias(self, config: Mapping[str, Any]) -> None:
        for key in ("attention_bias", "mlp_bias", "qkv_bias"):
            if config.get(key) not in (None, False):
                raise ConversionError(f"config.json: {key} is not supported for Qwen3")

    def _validate_declared_dtype(self, config: Mapping[str, Any]) -> None:
        for key in ("dtype", "torch_dtype"):
            value = config.get(key)
            if value is None:
                continue
            if not isinstance(value, str) or value.lower() not in {
                "bf16",
                "bfloat16",
            }:
                raise ConversionError(
                    f"config.json: {key} must be BF16; dtype conversion is unsupported"
                )

    def _resolve_rope_theta(self, config: Mapping[str, Any]) -> float:
        candidates: list[tuple[str, float]] = []
        top_level_theta = config.get("rope_theta")
        if top_level_theta is not None:
            candidates.append(
                (
                    "rope_theta",
                    _positive_number(top_level_theta, "rope_theta"),
                )
            )
        top_level_partial = config.get("partial_rotary_factor")
        if top_level_partial is not None and (
            _positive_number(
                top_level_partial,
                "partial_rotary_factor",
            )
            != 1.0
        ):
            raise ConversionError(
                "config.json: partial rotary embeddings are not supported"
            )
        for key in ("rope_scaling", "rope_parameters"):
            value = config.get(key)
            if value in (None, {}):
                continue
            if key == "rope_parameters" and isinstance(value, Mapping):
                if set(value) == {"full_attention"}:
                    value = value["full_attention"]
                elif any(
                    name in value for name in ("sliding_attention", "full_attention")
                ):
                    raise ConversionError(
                        "config.json: per-layer RoPE parameters are not supported"
                    )
            theta = self._validate_default_rope_parameters(value, key)
            if theta is not None:
                candidates.append((f"{key}.rope_theta", theta))
        if not candidates:
            raise ConversionError("config.json: default RoPE requires rope_theta")
        expected = candidates[0][1]
        for field, value in candidates[1:]:
            if value != expected:
                raise ConversionError(f"config.json: {field} conflicts with rope_theta")
        return expected

    def _validate_default_rope_parameters(
        self,
        value: Any,
        field: str,
    ) -> float | None:
        if not isinstance(value, Mapping):
            raise ConversionError(f"config.json: {field} must be null or an object")
        rope_type = value.get("rope_type", value.get("type"))
        if rope_type not in (None, "default"):
            raise ConversionError(
                f"config.json: rope scaling {rope_type!r} is not supported"
            )
        if (
            "rope_type" in value
            and "type" in value
            and value["rope_type"] != value["type"]
        ):
            raise ConversionError(f"config.json: {field}.rope_type conflicts with type")
        if set(value) - {
            "partial_rotary_factor",
            "rope_theta",
            "rope_type",
            "type",
        }:
            raise ConversionError(
                "config.json: non-default RoPE scaling parameters are not supported"
            )
        partial = value.get("partial_rotary_factor")
        if partial is not None and (
            _positive_number(
                partial,
                f"{field}.partial_rotary_factor",
            )
            != 1.0
        ):
            raise ConversionError(
                "config.json: partial rotary embeddings are not supported"
            )
        theta = value.get("rope_theta")
        if theta is None:
            return None
        return _positive_number(theta, f"{field}.rope_theta")


def import_external_model(model: ExternalModel) -> ImportedModel:
    importer = Qwen3Importer()
    if importer.supports(model):
        return importer.import_model(model)
    raise ConversionError(
        f"no importer supports model type {model.metadata.model_type!r}"
    )


def _required_int(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConversionError(f"config.json: {key} must be a positive integer")
    return value


def _required_number(config: Mapping[str, Any], key: str) -> float:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConversionError(f"config.json: {key} must be a number")
    result = float(value)
    if result != result or result in {float("inf"), float("-inf")}:
        raise ConversionError(f"config.json: {key} must be finite")
    return result


def _positive_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConversionError(f"config.json: {field} must be a number")
    result = float(value)
    if result != result or result in {float("inf"), float("-inf")} or result <= 0:
        raise ConversionError(f"config.json: {field} must be finite and positive")
    return result


def _required_string(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value:
        raise ConversionError(f"config.json: {key} must be a non-empty string")
    return value


def _required_bool(config: Mapping[str, Any], key: str) -> bool:
    value = config.get(key)
    if not isinstance(value, bool):
        raise ConversionError(f"config.json: {key} must be boolean")
    return value


def _element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for dimension in shape:
        count *= dimension
    return count
