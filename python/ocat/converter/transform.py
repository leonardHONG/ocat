from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ocat.converter.errors import ConversionError
from ocat.converter.schema import DataType, TensorLayout, TensorRole


class TransformOp(str, Enum):
    COPY = "copy"
    CONCAT_AXIS_0 = "concat_axis_0"
    ALIAS = "alias"


@dataclass(frozen=True)
class TransformNode:
    output: str
    op: TransformOp
    dtype: DataType
    shape: tuple[int, ...]
    role: TensorRole
    layout: TensorLayout
    layer: int | None = None
    inputs: tuple[str, ...] = ()
    alias_of: str | None = None

    def __post_init__(self) -> None:
        if not self.output:
            raise ConversionError("transform output must not be empty")
        if not isinstance(self.op, TransformOp):
            raise ConversionError(f"{self.output}: invalid transform operation")
        if not isinstance(self.dtype, DataType):
            raise ConversionError(f"{self.output}: invalid transform dtype")
        if not self.shape or any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
            for dimension in self.shape
        ):
            raise ConversionError(f"{self.output}: invalid transform shape")
        if not isinstance(self.role, TensorRole):
            raise ConversionError(f"{self.output}: invalid tensor role")
        if not isinstance(self.layout, TensorLayout):
            raise ConversionError(f"{self.output}: invalid tensor layout")
        if self.op == TransformOp.COPY:
            if len(self.inputs) != 1 or self.alias_of is not None:
                raise ConversionError(
                    f"{self.output}: COPY requires one input and no alias target"
                )
        elif self.op == TransformOp.CONCAT_AXIS_0:
            if len(self.inputs) < 2 or self.alias_of is not None:
                raise ConversionError(
                    f"{self.output}: CONCAT_AXIS_0 requires multiple inputs"
                )
        elif self.inputs or not self.alias_of:
            raise ConversionError(f"{self.output}: ALIAS requires only an alias target")
        if any(not name for name in self.inputs):
            raise ConversionError(f"{self.output}: transform inputs must not be empty")

    @property
    def size_bytes(self) -> int:
        element_size = {
            DataType.F32: 4,
            DataType.F16: 2,
            DataType.BF16: 2,
            DataType.FP8_E4M3: 1,
            DataType.FP8_E5M2: 1,
            DataType.INT8: 1,
            DataType.INT4: 0,
        }[self.dtype]
        if element_size == 0:
            raise ConversionError(
                f"{self.output}: packed INT4 size requires quantization metadata"
            )
        elements = 1
        for dimension in self.shape:
            elements *= dimension
        return elements * element_size


@dataclass(frozen=True)
class TransformPlan:
    nodes: tuple[TransformNode, ...]

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ConversionError("transform plan must not be empty")
        outputs: dict[str, TransformNode] = {}
        for node in self.nodes:
            if not isinstance(node, TransformNode):
                raise ConversionError("transform plan contains an invalid node")
            if node.output in outputs:
                raise ConversionError(
                    f"transform output {node.output!r} is defined more than once"
                )
            if node.op == TransformOp.ALIAS:
                target = outputs.get(node.alias_of or "")
                if target is None:
                    raise ConversionError(
                        f"{node.output}: alias target must precede the alias"
                    )
                if target.op == TransformOp.ALIAS:
                    raise ConversionError(
                        f"{node.output}: alias target must be a physical tensor"
                    )
                if (
                    node.dtype != target.dtype
                    or node.shape != target.shape
                    or node.layout != target.layout
                ):
                    raise ConversionError(
                        f"{node.output}: alias dtype, shape, and layout "
                        "must match target"
                    )
            outputs[node.output] = node

    @property
    def physical_nodes(self) -> tuple[TransformNode, ...]:
        return tuple(node for node in self.nodes if node.op != TransformOp.ALIAS)

    @property
    def aliases(self) -> tuple[TransformNode, ...]:
        return tuple(node for node in self.nodes if node.op == TransformOp.ALIAS)

    @property
    def source_names(self) -> frozenset[str]:
        return frozenset(name for node in self.nodes for name in node.inputs)
