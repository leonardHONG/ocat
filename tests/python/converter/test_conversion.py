import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ocat.convert import main as convert_main
from ocat.converter import (
    ArtifactBuilder,
    ArtifactValidationError,
    ArtifactValidator,
    ConversionError,
    Qwen3Importer,
    SourceScanner,
    TensorIndex,
    TransformOp,
    build_artifact,
    parse_size,
    validate_artifact,
)
from ocat.converter.source import read_safetensors_header


def _shape_bytes(shape: tuple[int, ...]) -> int:
    elements = 1
    for dimension in shape:
        elements *= dimension
    return elements * 2


def _qwen3_shapes(
    *,
    tied_embeddings: bool = True,
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (7, 4),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        shapes.update(
            {
                f"{prefix}.input_layernorm.weight": (4,),
                f"{prefix}.self_attn.q_proj.weight": (6, 4),
                f"{prefix}.self_attn.k_proj.weight": (3, 4),
                f"{prefix}.self_attn.v_proj.weight": (3, 4),
                f"{prefix}.self_attn.q_norm.weight": (3,),
                f"{prefix}.self_attn.k_norm.weight": (3,),
                f"{prefix}.self_attn.o_proj.weight": (4, 6),
                f"{prefix}.post_attention_layernorm.weight": (4,),
                f"{prefix}.mlp.gate_proj.weight": (5, 4),
                f"{prefix}.mlp.up_proj.weight": (5, 4),
                f"{prefix}.mlp.down_proj.weight": (4, 5),
            }
        )
    shapes["model.norm.weight"] = (4,)
    if not tied_embeddings:
        shapes["lm_head.weight"] = (7, 4)
    return shapes


def _base_config(*, tied_embeddings: bool = True) -> dict[str, object]:
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "dtype": "bfloat16",
        "head_dim": 3,
        "hidden_act": "silu",
        "hidden_size": 4,
        "intermediate_size": 5,
        "max_position_embeddings": 128,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "sliding_window": None,
        "tie_word_embeddings": tied_embeddings,
        "vocab_size": 7,
    }


def _write_source(
    root: Path,
    *,
    config_updates: dict[str, object] | None = None,
    tensor_updates: dict[str, tuple[str, tuple[int, ...]]] | None = None,
    tied_embeddings: bool = True,
) -> dict[str, bytes]:
    config = _base_config(tied_embeddings=tied_embeddings)
    if config_updates:
        config.update(config_updates)
    (root / "config.json").write_text(
        json.dumps(config, sort_keys=True),
        encoding="utf-8",
    )
    (root / "generation_config.json").write_text(
        json.dumps({"do_sample": False, "eos_token_id": 6}),
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_bytes(b'{"version":"1.0"}\n')
    tensor_specs = {
        name: ("BF16", shape)
        for name, shape in _qwen3_shapes(tied_embeddings=tied_embeddings).items()
    }
    if tensor_updates:
        tensor_specs.update(tensor_updates)
    payloads: dict[str, bytes] = {}
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    for seed, (name, (dtype, shape)) in enumerate(tensor_specs.items(), start=1):
        element_size = 2 if dtype in {"BF16", "F16"} else 4
        size = (_shape_bytes(shape) // 2) * element_size
        payload = bytes((seed * 17 + offset) % 256 for offset in range(size))
        payloads[name] = payload
        header[name] = {
            "data_offsets": [cursor, cursor + size],
            "dtype": dtype,
            "shape": list(shape),
        }
        cursor += size
    encoded_header = json.dumps(
        header,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    encoded_header += b" " * (-len(encoded_header) % 8)
    with (root / "model.safetensors").open("wb") as output:
        output.write(struct.pack("<Q", len(encoded_header)))
        output.write(encoded_header)
        for name in tensor_specs:
            output.write(payloads[name])
    return payloads


def _artifact_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _rewrite_source_as_sharded(root: Path, payloads: dict[str, bytes]) -> None:
    (root / "model.safetensors").unlink()
    names = tuple(payloads)
    groups = (names[::2], names[1::2])
    weight_map: dict[str, str] = {}
    for shard_index, group in enumerate(groups, start=1):
        shard_name = f"model-{shard_index:05d}-of-00002.safetensors"
        header: dict[str, object] = {"__metadata__": {"format": "pt"}}
        cursor = 0
        for name in group:
            payload = payloads[name]
            shape = _qwen3_shapes()[name]
            header[name] = {
                "data_offsets": [cursor, cursor + len(payload)],
                "dtype": "BF16",
                "shape": list(shape),
            }
            cursor += len(payload)
            weight_map[name] = shard_name
        encoded = json.dumps(
            header,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        encoded += b" " * (-len(encoded) % 8)
        with (root / shard_name).open("wb") as output:
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            for name in group:
                output.write(payloads[name])
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(len(payload) for payload in payloads.values())
                },
                "weight_map": weight_map,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _output_tensor(root: Path, index: TensorIndex, name: str) -> bytes:
    descriptor = index.tensors[name]
    assert descriptor.storage_file is not None
    assert descriptor.storage_key is not None
    shard = root / descriptor.storage_file
    header = read_safetensors_header(shard)
    entry = header.tensors[descriptor.storage_key]
    with shard.open("rb") as stream:
        stream.seek(8 + header.header_size + entry.data_start)
        return stream.read(entry.size_bytes)


class Qwen3ImporterTest(unittest.TestCase):
    def test_builds_complete_transform_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_source(root)
            imported = Qwen3Importer().import_model(SourceScanner().scan(root))
        self.assertEqual(imported.model_spec.head_dim, 3)
        self.assertEqual(imported.model_spec.hidden_size, 4)
        qkv = next(
            node
            for node in imported.transform_plan.nodes
            if node.output == "layers.0.qkv.weight"
        )
        self.assertEqual(qkv.op, TransformOp.CONCAT_AXIS_0)
        self.assertEqual(qkv.shape, (12, 4))
        self.assertEqual(
            imported.transform_plan.nodes[-1].op,
            TransformOp.ALIAS,
        )
        self.assertEqual(
            imported.transform_plan.source_names,
            frozenset(_qwen3_shapes()),
        )

    def test_untied_lm_head_is_copied(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_source(root, tied_embeddings=False)
            imported = Qwen3Importer().import_model(SourceScanner().scan(root))
        lm_head = imported.transform_plan.nodes[-1]
        self.assertEqual(lm_head.op, TransformOp.COPY)
        self.assertEqual(lm_head.inputs, ("lm_head.weight",))

    def test_rejects_wrong_shape_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_source(
                root,
                tensor_updates={
                    "model.layers.1.self_attn.k_proj.weight": (
                        "BF16",
                        (4, 4),
                    )
                },
            )
            with self.assertRaisesRegex(ConversionError, "expected shape"):
                Qwen3Importer().import_model(SourceScanner().scan(root))

    def test_rejects_dtype_cast(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_source(
                root,
                tensor_updates={
                    "model.norm.weight": ("F16", (4,)),
                },
            )
            with self.assertRaisesRegex(ConversionError, "dtype conversion"):
                Qwen3Importer().import_model(SourceScanner().scan(root))

    def test_rejects_unconsumed_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_source(
                root,
                tensor_updates={"unexpected.weight": ("BF16", (1,))},
            )
            with self.assertRaisesRegex(ConversionError, "unconsumed"):
                Qwen3Importer().import_model(SourceScanner().scan(root))

    def test_rejects_unsupported_configurations(self) -> None:
        cases = (
            ({"auto_map": {"AutoModel": "model.Model"}}, "remote"),
            ({"quantization_config": {"bits": 4}}, "quantized"),
            ({"sliding_window": 64}, "sliding-window"),
            ({"attention_bias": True}, "attention_bias"),
            ({"dtype": "float16"}, "dtype conversion"),
            ({"rope_scaling": {"rope_type": "linear"}}, "rope scaling"),
            (
                {
                    "rope_parameters": {
                        "factor": 2.0,
                        "rope_theta": 1_000_000.0,
                        "rope_type": "linear",
                    }
                },
                "rope scaling",
            ),
            (
                {"layer_types": ["full_attention", "sliding_attention"]},
                "sliding attention",
            ),
            (
                {"layer_types": ["full_attention"]},
                "length must equal",
            ),
            (
                {"layer_types": ["full_attention", "chunked_attention"]},
                "unsupported attention type",
            ),
            ({"partial_rotary_factor": 0.5}, "partial rotary"),
            ({"num_hidden_layers": 4097}, "supported limit"),
        )
        for updates, message in cases:
            with self.subTest(updates=updates):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    _write_source(root, config_updates=updates)
                    with self.assertRaisesRegex(ConversionError, message):
                        Qwen3Importer().import_model(SourceScanner().scan(root))

    def test_accepts_default_rope_parameters_without_legacy_theta(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_source(root)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            del config["rope_theta"]
            config["layer_types"] = ["full_attention", "full_attention"]
            config["rope_parameters"] = {
                "full_attention": {
                    "partial_rotary_factor": 1.0,
                    "rope_theta": 1_000_000.0,
                    "rope_type": "default",
                }
            }
            config_path.write_text(
                json.dumps(config, sort_keys=True),
                encoding="utf-8",
            )
            imported = Qwen3Importer().import_model(SourceScanner().scan(root))
        self.assertEqual(imported.model_spec.rope.theta, 1_000_000.0)

    def test_rejects_conflicting_rope_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_source(
                root,
                config_updates={
                    "rope_parameters": {
                        "rope_theta": 500_000.0,
                        "rope_type": "default",
                    }
                },
            )
            with self.assertRaisesRegex(ConversionError, "conflicts"):
                Qwen3Importer().import_model(SourceScanner().scan(root))


class ArtifactBuildTest(unittest.TestCase):
    def test_builds_streaming_artifact_and_explicit_alias(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            payloads = _write_source(source)
            output = base / "artifact"
            build_artifact(
                source,
                output,
                max_shard_size=200,
                chunk_size=3,
            )
            validated = validate_artifact(output)
            index = validated.tensor_index
            lm_head = index.tensors["lm_head.weight"]
            self.assertEqual(lm_head.alias_of, "token_embedding.weight")
            self.assertIsNone(lm_head.storage_file)
            self.assertIsNone(lm_head.storage_key)
            self.assertIsNone(lm_head.sha256)
            qkv = _output_tensor(output, index, "layers.0.qkv.weight")
            self.assertEqual(
                qkv,
                payloads["model.layers.0.self_attn.q_proj.weight"]
                + payloads["model.layers.0.self_attn.k_proj.weight"]
                + payloads["model.layers.0.self_attn.v_proj.weight"],
            )
            gate_up = _output_tensor(
                output,
                index,
                "layers.1.gate_up.weight",
            )
            self.assertEqual(
                gate_up,
                payloads["model.layers.1.mlp.gate_proj.weight"]
                + payloads["model.layers.1.mlp.up_proj.weight"],
            )
            physical_keys = {
                name
                for relative in validated.manifest.weight_files
                for name in read_safetensors_header(output / relative).tensors
            }
            self.assertNotIn("lm_head.weight", physical_keys)
            self.assertGreater(len(validated.manifest.weight_files), 1)

    def test_two_builds_are_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            first = base / "first"
            second = base / "second"
            build_artifact(source, first, max_shard_size=256, chunk_size=7)
            build_artifact(source, second, max_shard_size=256, chunk_size=11)
            self.assertEqual(_artifact_files(first), _artifact_files(second))

    def test_builds_from_sharded_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            payloads = _write_source(source)
            _rewrite_source_as_sharded(source, payloads)
            output = base / "artifact"
            build_artifact(source, output, max_shard_size=256, chunk_size=5)
            validated = validate_artifact(output)
            self.assertEqual(
                _output_tensor(
                    output,
                    validated.tensor_index,
                    "layers.1.qkv.weight",
                ),
                payloads["model.layers.1.self_attn.q_proj.weight"]
                + payloads["model.layers.1.self_attn.k_proj.weight"]
                + payloads["model.layers.1.self_attn.v_proj.weight"],
            )

    def test_rejects_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            output.mkdir()
            marker = output / "keep"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ConversionError, "already exists"):
                build_artifact(source, output)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_source_validation_failure_leaves_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(
                source,
                tensor_updates={
                    "model.layers.0.self_attn.q_proj.weight": (
                        "BF16",
                        (5, 4),
                    )
                },
            )
            output = base / "artifact"
            with self.assertRaises(ConversionError):
                build_artifact(source, output)
            self.assertFalse(output.exists())

    def test_rejects_same_size_source_replacement_after_scan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            imported = Qwen3Importer().import_model(SourceScanner().scan(source))
            weight_path = source / "model.safetensors"
            replacement = bytearray(weight_path.read_bytes())
            replacement[-1] ^= 1
            replacement_path = source / "replacement"
            replacement_path.write_bytes(replacement)
            replacement_path.replace(weight_path)
            output = base / "artifact"
            with self.assertRaisesRegex(
                ConversionError,
                "source file changed after scan",
            ):
                ArtifactBuilder(max_shard_size=256, chunk_size=5).build(
                    imported,
                    output,
                )
            self.assertFalse(output.exists())
            self.assertEqual(list(base.glob(".artifact.tmp-*")), [])

    def test_rejects_tokenizer_replacement_after_scan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            imported = Qwen3Importer().import_model(SourceScanner().scan(source))
            tokenizer = source / "tokenizer.json"
            replacement = base / "replacement-tokenizer.json"
            replacement.write_bytes(b'{"version":"2.0"}\n')
            replacement.replace(tokenizer)
            output = base / "artifact"

            with self.assertRaisesRegex(
                ConversionError,
                "tokenizer source file changed after scan",
            ):
                ArtifactBuilder(max_shard_size=256, chunk_size=5).build(
                    imported,
                    output,
                )
            self.assertFalse(output.exists())
            self.assertEqual(list(base.glob(".artifact.tmp-*")), [])

    def test_rejects_tokenizer_symlink_target_swap_after_scan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            imported = Qwen3Importer().import_model(SourceScanner().scan(source))
            tokenizer = source / "tokenizer.json"
            outside = base / "outside-tokenizer.json"
            outside.write_bytes(tokenizer.read_bytes())
            tokenizer.unlink()
            try:
                tokenizer.symlink_to(outside)
            except OSError as error:
                self.skipTest(f"symbolic links are unavailable: {error}")
            output = base / "artifact"

            with self.assertRaisesRegex(
                ConversionError,
                "tokenizer source target changed after scan",
            ):
                ArtifactBuilder(max_shard_size=256, chunk_size=5).build(
                    imported,
                    output,
                )
            self.assertFalse(output.exists())
            self.assertEqual(list(base.glob(".artifact.tmp-*")), [])

    def test_rejects_header_change_after_scan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            imported = Qwen3Importer().import_model(SourceScanner().scan(source))
            weight_path = source / "model.safetensors"
            data = bytearray(weight_path.read_bytes())
            marker = data.index(b'"format":"pt"') + len(b'"format":"')
            data[marker : marker + 2] = b"xx"
            weight_path.write_bytes(data)
            output = base / "artifact"
            with self.assertRaisesRegex(
                ConversionError,
                "changed after scan",
            ):
                ArtifactBuilder(max_shard_size=256, chunk_size=5).build(
                    imported,
                    output,
                )
            self.assertFalse(output.exists())

    def test_validator_detects_file_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            manifest = build_artifact(source, output)
            shard = output / manifest.weight_files[0]
            data = bytearray(shard.read_bytes())
            data[-1] ^= 1
            shard.write_bytes(data)
            with self.assertRaisesRegex(
                ArtifactValidationError,
                "SHA-256 mismatch",
            ):
                validate_artifact(output)

    def test_validator_checks_tensor_hash_after_file_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            manifest = build_artifact(source, output)
            shard_relative = manifest.weight_files[0]
            shard = output / shard_relative
            data = bytearray(shard.read_bytes())
            data[-1] ^= 1
            shard.write_bytes(data)
            manifest_document = json.loads((output / "manifest.json").read_text())
            for record in manifest_document["files"]:
                if record["path"] == shard_relative:
                    record["sha256"] = hashlib.sha256(data).hexdigest()
            (output / "manifest.json").write_text(
                json.dumps(
                    manifest_document,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ArtifactValidationError,
                "tensor payload SHA-256 mismatch",
            ):
                validate_artifact(output)

    def test_validator_detects_unlisted_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            build_artifact(source, output)
            (output / "extra.txt").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(
                ArtifactValidationError,
                "unexpected files",
            ):
                validate_artifact(output)

    def test_validator_rejects_case_insensitive_inventory_collision(self) -> None:
        if os.path.normcase("Model.JSON") == os.path.normcase("model.json"):
            self.skipTest("filesystem does not support case-distinct paths")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            build_artifact(source, output)
            (output / "Model.JSON").write_bytes((output / "model.json").read_bytes())

            with self.assertRaisesRegex(
                ArtifactValidationError,
                "case-insensitive collision",
            ):
                validate_artifact(output)

    def test_validator_opens_each_artifact_file_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            build_artifact(source, output)
            expected = set(_artifact_files(output))
            open_counts: dict[str, int] = {}
            original_open = Path.open

            def tracking_open(path: Path, *args: object, **kwargs: object):
                try:
                    relative = path.relative_to(output).as_posix()
                except ValueError:
                    return original_open(path, *args, **kwargs)
                open_counts[relative] = open_counts.get(relative, 0) + 1
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", tracking_open):
                validate_artifact(output)

            self.assertEqual(set(open_counts), expected)
            self.assertTrue(all(count == 1 for count in open_counts.values()))

    def test_validator_detects_change_to_held_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            build_artifact(source, output)
            tokenizer = output / "tokenizer" / "tokenizer.json"
            original = ArtifactValidator._validate_supported_model

            def validate_and_change_file(
                validator: ArtifactValidator,
                *args: object,
            ) -> None:
                original(validator, *args)
                try:
                    tokenizer.write_bytes(b'{"version":"2.0"}\n')
                except PermissionError as error:
                    raise unittest.SkipTest(
                        f"open files cannot be modified: {error}"
                    ) from error

            with patch.object(
                ArtifactValidator,
                "_validate_supported_model",
                validate_and_change_file,
            ):
                with self.assertRaisesRegex(
                    ArtifactValidationError,
                    "changed during validation",
                ):
                    validate_artifact(output)

    def test_validator_rejects_symbolic_linked_artifact_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            build_artifact(source, output)
            tokenizer = output / "tokenizer" / "tokenizer.json"
            outside = base / "outside-tokenizer.json"
            outside.write_bytes(tokenizer.read_bytes())
            tokenizer.unlink()
            try:
                tokenizer.symlink_to(outside)
            except OSError as error:
                self.skipTest(f"symbolic links are unavailable: {error}")
            with self.assertRaisesRegex(
                ArtifactValidationError,
                "symbolic links",
            ):
                validate_artifact(output)

    def test_cli_build_and_validate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            build_stdout = io.StringIO()
            with redirect_stdout(build_stdout):
                convert_main(
                    [
                        "build",
                        "--model",
                        str(source),
                        "--out",
                        str(output),
                        "--max-shard-size",
                        "256B",
                        "--chunk-size",
                        "3B",
                    ]
                )
            self.assertEqual(
                json.loads(build_stdout.getvalue())["artifact"],
                str(output),
            )
            validate_stdout = io.StringIO()
            with redirect_stdout(validate_stdout):
                convert_main(["validate", "--artifact", str(output)])
            self.assertEqual(
                json.loads(validate_stdout.getvalue())["tensor_count"],
                19,
            )

    def test_rejects_output_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "missing" / ".." / "artifact"
            with self.assertRaisesRegex(ConversionError, "traversal"):
                build_artifact(source, output)
            self.assertFalse((base / "missing").exists())
            self.assertFalse((base / "artifact").exists())

    def test_rejects_symbolic_link_in_output_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            real_parent = base / "real"
            real_parent.mkdir()
            linked_parent = base / "linked"
            try:
                linked_parent.symlink_to(real_parent, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"symbolic links are unavailable: {error}")
            with self.assertRaisesRegex(ConversionError, "symbolic links"):
                build_artifact(source, linked_parent / "artifact")
            self.assertFalse((real_parent / "artifact").exists())

    def test_atomic_publish_does_not_replace_late_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            original_validate = ArtifactValidator.validate

            def validate_and_create_target(
                validator: ArtifactValidator,
                artifact: Path,
            ):
                result = original_validate(validator, artifact)
                output.mkdir()
                (output / "marker").write_text("keep", encoding="utf-8")
                return result

            with patch.object(
                ArtifactValidator,
                "validate",
                validate_and_create_target,
            ):
                with self.assertRaisesRegex(ConversionError, "already exists"):
                    build_artifact(source, output)
            self.assertEqual(
                (output / "marker").read_text(encoding="utf-8"),
                "keep",
            )
            self.assertEqual(list(base.glob(".artifact.tmp-*")), [])

    def test_tensor_hashes_cover_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source"
            source.mkdir()
            _write_source(source)
            output = base / "artifact"
            build_artifact(source, output)
            validated = validate_artifact(output)
            for name, descriptor in validated.tensor_index.tensors.items():
                if descriptor.alias_of is not None:
                    continue
                self.assertEqual(
                    descriptor.sha256,
                    hashlib.sha256(
                        _output_tensor(output, validated.tensor_index, name)
                    ).hexdigest(),
                )


class ConverterUtilityTest(unittest.TestCase):
    def test_parse_size(self) -> None:
        self.assertEqual(parse_size("1GiB"), 1024**3)
        self.assertEqual(parse_size("32MiB"), 32 * 1024**2)
        self.assertEqual(parse_size("7"), 7)
        with self.assertRaises(ValueError):
            parse_size("1GB")

    def test_cli_rejects_removed_dtype_option(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            convert_main(
                [
                    "build",
                    "--model",
                    "model",
                    "--out",
                    "artifact",
                    "--dtype",
                    "bf16",
                ]
            )
        self.assertIn("unrecognized arguments: --dtype bf16", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
