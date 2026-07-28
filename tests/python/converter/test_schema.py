import json
import operator
import unittest

from ocat.converter.schema import (
    ActivationType,
    ArtifactFile,
    ArtifactManifest,
    DataType,
    KVQuantSpec,
    KVQuantType,
    ModelSpec,
    NormType,
    QuantizationSpec,
    RopeScalingType,
    RopeSpec,
    SchemaError,
    SourceModel,
    TensorDescriptor,
    TensorIndex,
    TensorLayout,
    TensorRole,
    WeightQuantSpec,
    WeightQuantType,
)


def make_model() -> ModelSpec:
    return ModelSpec(
        num_layers=28,
        hidden_size=1024,
        intermediate_size=3072,
        vocab_size=151936,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=128,
        max_position_embeddings=40960,
        norm_type=NormType.RMS_NORM,
        activation=ActivationType.SILU,
        rms_norm_eps=1e-6,
        rope=RopeSpec(
            theta=1_000_000.0,
            scaling_type=RopeScalingType.NONE,
        ),
        tied_embeddings=True,
        qkv_bias=False,
        qk_norm=True,
        weight_dtype=DataType.BF16,
        activation_dtype=DataType.BF16,
        kv_dtype=DataType.BF16,
    )


def artifact_file(path: str) -> ArtifactFile:
    return ArtifactFile(path=path, size_bytes=0, sha256="0" * 64)


class ModelSpecTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        model = make_model()
        self.assertEqual(ModelSpec.from_json(model.to_json()), model)

    def test_rejects_unknown_key(self) -> None:
        document = make_model().to_dict()
        document["model_family"] = "qwen3"
        with self.assertRaisesRegex(SchemaError, "unknown keys"):
            ModelSpec.from_dict(document)

    def test_rejects_invalid_gqa(self) -> None:
        document = make_model().to_dict()
        document["num_kv_heads"] = 3
        with self.assertRaisesRegex(SchemaError, "must be divisible"):
            ModelSpec.from_dict(document)

    def test_rejects_duplicate_json_key(self) -> None:
        text = (
            make_model()
            .to_json()
            .replace(
                '"schema_version": 1,',
                '"schema_version": 1, "schema_version": 1,',
            )
        )
        with self.assertRaisesRegex(SchemaError, "duplicate key"):
            ModelSpec.from_json(text)

    def test_output_is_deterministic(self) -> None:
        encoded = make_model().to_json()
        self.assertEqual(encoded, make_model().to_json())
        self.assertTrue(encoded.endswith("\n"))
        self.assertEqual(json.loads(encoded)["model_kind"], "dense_decoder")


class ArtifactSchemaTest(unittest.TestCase):
    def test_manifest_round_trip(self) -> None:
        manifest = ArtifactManifest(
            source=SourceModel(
                reference="Qwen/Qwen3-0.6B",
                revision="0123456789abcdef",
                model_type="qwen3",
                architectures=("Qwen3ForCausalLM",),
            ),
            weight_files=("weights/model-00001-of-00002.safetensors",),
            files=(
                artifact_file("model.json"),
                artifact_file("tensors.index.json"),
                artifact_file("quant.json"),
                artifact_file("weights/model-00001-of-00002.safetensors"),
            ),
            tokenizer_directory=None,
            generation_config_file=None,
        )
        self.assertEqual(
            ArtifactManifest.from_json(manifest.to_json()),
            manifest,
        )

    def test_manifest_rejects_path_traversal(self) -> None:
        with self.assertRaisesRegex(SchemaError, "relative artifact path"):
            ArtifactManifest(
                source=SourceModel(
                    reference="local",
                    revision=None,
                    model_type="qwen3",
                    architectures=(),
                ),
                weight_files=("../model.safetensors",),
                files=(artifact_file("model.safetensors"),),
            )

    def test_manifest_rejects_non_normalized_path(self) -> None:
        with self.assertRaisesRegex(SchemaError, "relative artifact path"):
            ArtifactManifest(
                source=SourceModel(
                    reference="local",
                    revision=None,
                    model_type="qwen3",
                    architectures=(),
                ),
                weight_files=("weights//model.safetensors",),
                files=(artifact_file("weights/model.safetensors"),),
            )

    def test_artifact_paths_reject_nonportable_components(self) -> None:
        cases = (
            (".", "relative artifact path"),
            ("weights/a:b.safetensors", "must not contain"),
            ("weights/a?.safetensors", "nonportable character"),
            ("weights/a\x00.safetensors", "nonportable character"),
            ("weights/a\x7f.safetensors", "nonportable character"),
            ("weights/模型.safetensors", "nonportable character"),
            ("weights/CON.safetensors", "reserved Windows name"),
            ("weights/aux", "reserved Windows name"),
            ("weights/com1.bin", "reserved Windows name"),
            ("weights/NUL .txt", "reserved Windows name"),
            ("weights/COM1 .bin", "reserved Windows name"),
            ("weights/CONIN$", "reserved Windows name"),
            ("weights/conout$.bin", "reserved Windows name"),
            ("weights/model.", "must not end"),
            ("weights/model ", "must not end"),
        )
        for path, message in cases:
            with self.subTest(path=path):
                with self.assertRaisesRegex(SchemaError, message):
                    artifact_file(path)
        self.assertEqual(
            artifact_file("weights/COM10.safetensors").path,
            "weights/COM10.safetensors",
        )

    def test_manifest_rejects_case_insensitive_path_collision(self) -> None:
        with self.assertRaisesRegex(SchemaError, "case-insensitive collision"):
            ArtifactManifest(
                source=SourceModel(
                    reference="local",
                    revision=None,
                    model_type="qwen3",
                    architectures=(),
                ),
                weight_files=("weights/model.safetensors",),
                files=(
                    artifact_file("model.json"),
                    artifact_file("Model.JSON"),
                    artifact_file("tensors.index.json"),
                    artifact_file("quant.json"),
                    artifact_file("weights/model.safetensors"),
                ),
                tokenizer_directory=None,
                generation_config_file=None,
            )

    def test_manifest_requires_file_records(self) -> None:
        with self.assertRaisesRegex(SchemaError, "missing referenced files"):
            ArtifactManifest(
                source=SourceModel(
                    reference="local",
                    revision=None,
                    model_type="qwen3",
                    architectures=(),
                ),
                weight_files=("weights/model.safetensors",),
                files=(
                    artifact_file("model.json"),
                    artifact_file("tensors.index.json"),
                    artifact_file("quant.json"),
                ),
                tokenizer_directory=None,
                generation_config_file=None,
            )

    def test_manifest_rejects_invalid_digest(self) -> None:
        with self.assertRaisesRegex(SchemaError, "SHA-256"):
            ArtifactFile(path="model.json", size_bytes=0, sha256="invalid")

    def test_manifest_cannot_hash_case_variant_of_itself(self) -> None:
        with self.assertRaisesRegex(SchemaError, "cannot hash itself"):
            artifact_file("Manifest.JSON")

    def test_tensor_index_round_trip(self) -> None:
        tensor_index = TensorIndex(
            tensors={
                "layers.0.qkv.weight": TensorDescriptor(
                    role=TensorRole.QKV,
                    layer=0,
                    storage_file="weights/model.safetensors",
                    storage_key="layers.0.qkv.weight",
                    dtype=DataType.BF16,
                    shape=(3072, 1024),
                    layout=TensorLayout.FUSED_QKV_ROW_MAJOR,
                    sha256="0" * 64,
                )
            }
        )
        self.assertEqual(
            TensorIndex.from_json(tensor_index.to_json()),
            tensor_index,
        )

    def test_tensor_index_rejects_case_insensitive_storage_collision(self) -> None:
        with self.assertRaisesRegex(SchemaError, "case-insensitive collision"):
            TensorIndex(
                tensors={
                    "embedding": TensorDescriptor(
                        role=TensorRole.TOKEN_EMBEDDING,
                        storage_file="weights/model.safetensors",
                        storage_key="embedding",
                        dtype=DataType.BF16,
                        shape=(8, 4),
                        layout=TensorLayout.ROW_MAJOR,
                        sha256="0" * 64,
                    ),
                    "final_norm": TensorDescriptor(
                        role=TensorRole.FINAL_NORM,
                        storage_file="Weights/model.safetensors",
                        storage_key="final_norm",
                        dtype=DataType.BF16,
                        shape=(4,),
                        layout=TensorLayout.ROW_MAJOR,
                        sha256="0" * 64,
                    ),
                }
            )

    def test_tensor_role_controls_layer_field(self) -> None:
        with self.assertRaisesRegex(SchemaError, "required for role"):
            TensorDescriptor(
                role=TensorRole.QKV,
                layer=None,
                storage_file="weights/model.safetensors",
                storage_key="qkv",
                dtype=DataType.BF16,
                shape=(3072, 1024),
                layout=TensorLayout.FUSED_QKV_ROW_MAJOR,
            )

    def test_tensor_index_rejects_duplicate_role_and_layer(self) -> None:
        first = TensorDescriptor(
            role=TensorRole.QKV,
            layer=0,
            storage_file="weights/model.safetensors",
            storage_key="qkv.first",
            dtype=DataType.BF16,
            shape=(3072, 1024),
            layout=TensorLayout.FUSED_QKV_ROW_MAJOR,
            sha256="0" * 64,
        )
        second = TensorDescriptor(
            role=TensorRole.QKV,
            layer=0,
            storage_file="weights/model.safetensors",
            storage_key="qkv.second",
            dtype=DataType.BF16,
            shape=(3072, 1024),
            layout=TensorLayout.FUSED_QKV_ROW_MAJOR,
            sha256="0" * 64,
        )
        with self.assertRaisesRegex(SchemaError, "same role and layer"):
            TensorIndex(tensors={"first": first, "second": second})

    def test_tensor_index_is_immutable(self) -> None:
        tensor_index = TensorIndex(
            tensors={
                "token_embedding": TensorDescriptor(
                    role=TensorRole.TOKEN_EMBEDDING,
                    storage_file="weights/model.safetensors",
                    storage_key="token_embedding",
                    dtype=DataType.BF16,
                    shape=(151936, 1024),
                    layout=TensorLayout.ROW_MAJOR,
                    sha256="0" * 64,
                )
            }
        )
        with self.assertRaises(TypeError):
            operator.setitem(
                tensor_index.tensors,
                "other",
                tensor_index.tensors["token_embedding"],
            )

    def test_tensor_index_round_trips_explicit_alias(self) -> None:
        embedding = TensorDescriptor(
            role=TensorRole.TOKEN_EMBEDDING,
            storage_file="weights/model.safetensors",
            storage_key="token_embedding.weight",
            dtype=DataType.BF16,
            shape=(151936, 1024),
            layout=TensorLayout.ROW_MAJOR,
            sha256="0" * 64,
        )
        lm_head = TensorDescriptor(
            role=TensorRole.LM_HEAD,
            alias_of="token_embedding.weight",
            dtype=DataType.BF16,
            shape=(151936, 1024),
            layout=TensorLayout.ROW_MAJOR,
        )
        index = TensorIndex(
            tensors={
                "token_embedding.weight": embedding,
                "lm_head.weight": lm_head,
            }
        )
        decoded = TensorIndex.from_json(index.to_json())
        self.assertEqual(decoded, index)
        self.assertIsNone(decoded.tensors["lm_head.weight"].storage_file)

    def test_tensor_alias_requires_physical_target(self) -> None:
        with self.assertRaisesRegex(SchemaError, "target does not exist"):
            TensorIndex(
                tensors={
                    "lm_head.weight": TensorDescriptor(
                        role=TensorRole.LM_HEAD,
                        alias_of="token_embedding.weight",
                        dtype=DataType.BF16,
                        shape=(151936, 1024),
                        layout=TensorLayout.ROW_MAJOR,
                    )
                }
            )

    def test_physical_tensor_requires_payload_digest(self) -> None:
        with self.assertRaisesRegex(SchemaError, "SHA-256"):
            TensorDescriptor(
                role=TensorRole.TOKEN_EMBEDDING,
                storage_file="weights/model.safetensors",
                storage_key="token_embedding.weight",
                dtype=DataType.BF16,
                shape=(151936, 1024),
                layout=TensorLayout.ROW_MAJOR,
            )

    def test_default_quantization_round_trip(self) -> None:
        quantization = QuantizationSpec()
        self.assertEqual(
            QuantizationSpec.from_json(quantization.to_json()),
            quantization,
        )

    def test_int4_requires_metadata(self) -> None:
        with self.assertRaisesRegex(SchemaError, "scale_dtype"):
            WeightQuantSpec(type=WeightQuantType.INT4)

    def test_fp8_kv_requires_fixed_scale_contract(self) -> None:
        with self.assertRaisesRegex(SchemaError, "scale_granularity"):
            KVQuantSpec(type=KVQuantType.FP8_E4M3)

    def test_quantized_configuration_round_trip(self) -> None:
        quantization = QuantizationSpec(
            weight_quant=WeightQuantSpec(
                type=WeightQuantType.INT4,
                group_size=128,
                scale_dtype=DataType.F16,
                layout="grouped_row_major",
            ),
            kv_quant=KVQuantSpec(
                type=KVQuantType.FP8_E4M3,
                scale_granularity="per_block_per_kv_head",
                scale_dtype=DataType.F32,
            ),
        )
        self.assertEqual(
            QuantizationSpec.from_json(quantization.to_json()),
            quantization,
        )


if __name__ == "__main__":
    unittest.main()
