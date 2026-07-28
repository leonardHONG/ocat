import io
import json
import operator
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ocat.convert import main as convert_main
from ocat.converter.source import (
    SourceScanError,
    SourceScanner,
    parse_safetensors_header,
    read_safetensors_header,
)
from ocat.converter.source.json_reader import (
    parse_json_object,
    read_json_object,
)

_DTYPE_SIZE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "I64": 8,
}


def _tensor_size(dtype: str, shape: tuple[int, ...]) -> int:
    elements = 1
    for dimension in shape:
        elements *= dimension
    return elements * _DTYPE_SIZE_BYTES[dtype]


def _encode_safetensors(
    tensors: dict[str, tuple[str, tuple[int, ...]]],
) -> bytes:
    cursor = 0
    header: dict[str, object] = {}
    for name, (dtype, shape) in tensors.items():
        size = _tensor_size(dtype, shape)
        header[name] = {
            "data_offsets": [cursor, cursor + size],
            "dtype": dtype,
            "shape": list(shape),
        }
        cursor += size
    return _encode_raw_safetensors(header, b"\0" * cursor)


def _encode_raw_safetensors(
    header: dict[str, object],
    payload: bytes,
) -> bytes:
    header_bytes = json.dumps(
        header,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...]]],
) -> int:
    data = _encode_safetensors(tensors)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sum(_tensor_size(dtype, shape) for dtype, shape in tensors.values())


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False),
        encoding="utf-8",
    )


def _write_config(
    root: Path,
    *,
    auto_map: object | None = None,
) -> None:
    config: dict[str, object] = {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 1024,
        "model_type": "qwen3",
    }
    if auto_map is not None:
        config["auto_map"] = auto_map
    _write_json(root / "config.json", config)


class _TrackingStream(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


class _ChunkedStream(io.BytesIO):
    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = 3
        return super().read(min(size, 3))


class JsonReaderTest(unittest.TestCase):
    def test_parses_object(self) -> None:
        self.assertEqual(
            parse_json_object(b'{"model_type":"qwen3"}', "config"),
            {"model_type": "qwen3"},
        )

    def test_rejects_duplicate_key(self) -> None:
        with self.assertRaisesRegex(SourceScanError, "duplicate key"):
            parse_json_object(b'{"a":1,"a":2}', "config")

    def test_rejects_nonstandard_constant(self) -> None:
        with self.assertRaisesRegex(SourceScanError, "invalid JSON constant"):
            parse_json_object(b'{"a":NaN}', "config")

    def test_rejects_non_object(self) -> None:
        with self.assertRaisesRegex(SourceScanError, "expected JSON object"):
            parse_json_object(b"[]", "config")

    def test_enforces_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_bytes(b'{"value":"too large"}')
            with self.assertRaisesRegex(SourceScanError, "exceeds"):
                read_json_object(path, max_bytes=8)


class SafeTensorsHeaderTest(unittest.TestCase):
    def test_records_header_and_file_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(_encode_safetensors({"a": ("BF16", (4,))}))
            header = read_safetensors_header(path)
            self.assertEqual(len(header.header_sha256), 64)
            self.assertIsNotNone(header.file_fingerprint)
            assert header.file_fingerprint is not None
            self.assertEqual(header.file_fingerprint.size_bytes, path.stat().st_size)
            self.assertEqual(
                header.file_fingerprint.header_sha256,
                header.header_sha256,
            )

    def test_parses_header_without_reading_payload(self) -> None:
        data = _encode_safetensors(
            {
                "a": ("F32", (2, 2)),
                "b": ("BF16", (4,)),
            }
        )
        header_size = struct.unpack("<Q", data[:8])[0]
        header_only = data[: 8 + header_size]
        stream = _TrackingStream(header_only)
        header = parse_safetensors_header(
            stream,
            file_size=len(data),
            context="memory",
        )
        self.assertEqual(stream.read_sizes, [8, header_size])
        self.assertEqual(tuple(header.tensors), ("a", "b"))
        self.assertEqual(header.tensors["a"].size_bytes, 16)
        self.assertEqual(header.tensors["b"].shape, (4,))

    def test_preserves_unknown_dtype(self) -> None:
        data = _encode_raw_safetensors(
            {
                "future": {
                    "data_offsets": [0, 3],
                    "dtype": "FUTURE3",
                    "shape": [1],
                }
            },
            b"\0" * 3,
        )
        header = parse_safetensors_header(
            io.BytesIO(data),
            file_size=len(data),
            context="memory",
        )
        self.assertEqual(header.tensors["future"].dtype, "FUTURE3")
        self.assertEqual(header.tensors["future"].size_bytes, 3)

    def test_handles_short_stream_reads(self) -> None:
        data = _encode_safetensors({"a": ("F32", (1,))})
        header = parse_safetensors_header(
            _ChunkedStream(data),
            file_size=len(data),
            context="memory",
        )
        self.assertEqual(header.tensors["a"].size_bytes, 4)

    def test_parses_string_metadata(self) -> None:
        data = _encode_raw_safetensors(
            {
                "__metadata__": {"format": "pt"},
                "a": {
                    "data_offsets": [0, 4],
                    "dtype": "F32",
                    "shape": [1],
                },
            },
            b"\0" * 4,
        )
        header = parse_safetensors_header(
            io.BytesIO(data),
            file_size=len(data),
            context="memory",
        )
        self.assertEqual(header.metadata, {"format": "pt"})

    def test_rejects_non_string_metadata(self) -> None:
        data = _encode_raw_safetensors(
            {
                "__metadata__": {"format": 1},
                "a": {
                    "data_offsets": [0, 4],
                    "dtype": "F32",
                    "shape": [1],
                },
            },
            b"\0" * 4,
        )
        with self.assertRaisesRegex(SourceScanError, "must be strings"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_rejects_shape_byte_mismatch(self) -> None:
        data = _encode_raw_safetensors(
            {
                "bad": {
                    "data_offsets": [0, 2],
                    "dtype": "F32",
                    "shape": [1],
                }
            },
            b"\0" * 2,
        )
        with self.assertRaisesRegex(SourceScanError, "does not match"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_rejects_overlapping_ranges(self) -> None:
        data = _encode_raw_safetensors(
            {
                "a": {
                    "data_offsets": [0, 4],
                    "dtype": "F32",
                    "shape": [1],
                },
                "b": {
                    "data_offsets": [2, 6],
                    "dtype": "F32",
                    "shape": [1],
                },
            },
            b"\0" * 6,
        )
        with self.assertRaisesRegex(SourceScanError, "overlaps"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_rejects_unindexed_gap(self) -> None:
        data = _encode_raw_safetensors(
            {
                "a": {
                    "data_offsets": [0, 4],
                    "dtype": "F32",
                    "shape": [1],
                },
                "b": {
                    "data_offsets": [8, 12],
                    "dtype": "F32",
                    "shape": [1],
                },
            },
            b"\0" * 12,
        )
        with self.assertRaisesRegex(SourceScanError, "unindexed gap"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_rejects_header_larger_than_file(self) -> None:
        data = struct.pack("<Q", 1024) + b"{}"
        with self.assertRaisesRegex(SourceScanError, "exceeds file size"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_rejects_header_with_leading_whitespace(self) -> None:
        header_data = b' {"a":{"data_offsets":[0,4],"dtype":"F32","shape":[1]}}'
        data = struct.pack("<Q", len(header_data)) + header_data + b"\0" * 4
        with self.assertRaisesRegex(SourceScanError, "must start"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_rejects_non_space_header_padding(self) -> None:
        header_data = b'{"a":{"data_offsets":[0,4],"dtype":"F32","shape":[1]}}\n'
        data = struct.pack("<Q", len(header_data)) + header_data + b"\0" * 4
        with self.assertRaisesRegex(SourceScanError, "padding"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_accepts_scalar_and_empty_tensor_at_boundary(self) -> None:
        data = _encode_raw_safetensors(
            {
                "empty": {
                    "data_offsets": [4, 4],
                    "dtype": "BF16",
                    "shape": [0, 8],
                },
                "scalar": {
                    "data_offsets": [0, 4],
                    "dtype": "F32",
                    "shape": [],
                },
            },
            b"\0" * 4,
        )
        header = parse_safetensors_header(
            io.BytesIO(data),
            file_size=len(data),
            context="memory",
        )
        self.assertEqual(header.tensors["scalar"].shape, ())
        self.assertEqual(header.tensors["empty"].size_bytes, 0)

    def test_rejects_empty_tensor_inside_data_range(self) -> None:
        data = _encode_raw_safetensors(
            {
                "empty": {
                    "data_offsets": [2, 2],
                    "dtype": "BF16",
                    "shape": [0],
                },
                "value": {
                    "data_offsets": [0, 4],
                    "dtype": "F32",
                    "shape": [1],
                },
            },
            b"\0" * 4,
        )
        with self.assertRaisesRegex(SourceScanError, "overlaps"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )

    def test_rejects_trailing_unindexed_data(self) -> None:
        data = _encode_raw_safetensors(
            {
                "value": {
                    "data_offsets": [0, 4],
                    "dtype": "F32",
                    "shape": [1],
                }
            },
            b"\0" * 8,
        )
        with self.assertRaisesRegex(SourceScanError, "complete file"):
            parse_safetensors_header(
                io.BytesIO(data),
                file_size=len(data),
                context="memory",
            )


class SourceScannerTest(unittest.TestCase):
    def test_scans_single_file_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(
                root,
                auto_map={"AutoModelForCausalLM": "modeling_qwen3.Qwen3Model"},
            )
            _write_json(root / "generation_config.json", {"top_p": 0.8})
            _write_json(root / "tokenizer.json", {"version": "1.0"})
            tensor_bytes = _write_safetensors(
                root / "model.safetensors",
                {
                    "model.embed_tokens.weight": ("BF16", (8, 4)),
                    "model.layers.0.self_attn.q_proj.weight": (
                        "BF16",
                        (4, 4),
                    ),
                },
            )

            model = SourceScanner().scan(root)
            metadata = model.metadata

            self.assertTrue(model.root.is_absolute())
            self.assertEqual(metadata.model_type, "qwen3")
            self.assertEqual(
                metadata.architectures,
                ("Qwen3ForCausalLM",),
            )
            self.assertEqual(metadata.weight_files, ("model.safetensors",))
            self.assertEqual(len(metadata.tensors), 2)
            self.assertEqual(metadata.total_tensor_bytes, tensor_bytes)
            self.assertEqual(metadata.dtype_counts, {"BF16": 2})
            self.assertEqual(metadata.tokenizer_files, ("tokenizer.json",))
            tokenizer_fingerprint = metadata.tokenizer_file_fingerprints[
                "tokenizer.json"
            ]
            self.assertEqual(
                tokenizer_fingerprint.resolved_path,
                (root / "tokenizer.json").resolve(),
            )
            self.assertEqual(
                tokenizer_fingerprint.size_bytes,
                (root / "tokenizer.json").stat().st_size,
            )
            self.assertIsNotNone(metadata.generation_config)
            self.assertTrue(metadata.has_remote_code)
            with self.assertRaises(TypeError):
                operator.setitem(metadata.config, "other", 1)
            with self.assertRaises(TypeError):
                operator.setitem(metadata.config["auto_map"], "other", 1)

    def test_rejects_case_insensitive_tokenizer_destination_collision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_safetensors(
                root / "model.safetensors",
                {"model.embed_tokens.weight": ("BF16", (8, 4))},
            )
            _write_json(root / "tokenizer.json", {"version": "1.0"})
            _write_json(root / "tokenizer" / "Tokenizer.JSON", {"version": "1.0"})

            with self.assertRaisesRegex(
                SourceScanError,
                "case-insensitive destination collision",
            ):
                SourceScanner().scan(root)

    def test_scans_sharded_model_and_reconciles_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            first_size = _write_safetensors(
                root / "model-00001-of-00002.safetensors",
                {"a": ("F32", (2,))},
            )
            second_size = _write_safetensors(
                root / "model-00002-of-00002.safetensors",
                {"b": ("BF16", (3,))},
            )
            _write_json(
                root / "model.safetensors.index.json",
                {
                    "metadata": {"total_size": first_size + second_size},
                    "weight_map": {
                        "a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors",
                    },
                },
            )

            metadata = SourceScanner().scan(root).metadata

            self.assertEqual(
                metadata.weight_index_file,
                "model.safetensors.index.json",
            )
            self.assertEqual(
                metadata.weight_files,
                (
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ),
            )
            self.assertEqual(tuple(metadata.tensors), ("a", "b"))
            first = metadata.tensors["a"]
            header = read_safetensors_header(root / "model-00001-of-00002.safetensors")
            self.assertEqual(first.file_offset, 8 + header.header_size)

    def test_scans_unicode_source_shard_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            shard = "模型-00001-of-00001.safetensors"
            total_size = _write_safetensors(
                root / shard,
                {"a": ("BF16", (3,))},
            )
            _write_json(
                root / "model.safetensors.index.json",
                {
                    "metadata": {"total_size": total_size},
                    "weight_map": {"a": shard},
                },
            )

            metadata = SourceScanner().scan(root).metadata

            self.assertEqual(metadata.weight_files, (shard,))
            self.assertEqual(tuple(metadata.tensors), ("a",))

    def test_rejects_missing_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_safetensors(
                root / "model.safetensors",
                {"a": ("F32", (1,))},
            )
            with self.assertRaisesRegex(SourceScanError, "required file"):
                SourceScanner().scan(root)

    def test_rejects_multiple_files_without_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_safetensors(
                root / "first.safetensors",
                {"a": ("F32", (1,))},
            )
            _write_safetensors(
                root / "second.safetensors",
                {"b": ("F32", (1,))},
            )
            with self.assertRaisesRegex(SourceScanError, "without an index"):
                SourceScanner().scan(root)

    def test_rejects_model_and_adapter_without_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_safetensors(
                root / "model.safetensors",
                {"a": ("F32", (1,))},
            )
            _write_safetensors(
                root / "adapter_model.safetensors",
                {"adapter": ("F32", (1,))},
            )
            with self.assertRaisesRegex(SourceScanError, "without an index"):
                SourceScanner().scan(root)

    def test_rejects_single_model_with_adapter_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_safetensors(
                root / "model.safetensors",
                {"a": ("F32", (1,))},
            )
            _write_safetensors(
                root / "adapter-00001-of-00001.safetensors",
                {"adapter": ("F32", (1,))},
            )
            _write_json(
                root / "adapter_model.safetensors.index.json",
                {"weight_map": {"adapter": "adapter-00001-of-00001.safetensors"}},
            )
            with self.assertRaisesRegex(
                SourceScanError,
                "single-file model",
            ):
                SourceScanner().scan(root)

    def test_rejects_pickle_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            (root / "pytorch_model.bin").write_bytes(b"pickle")
            with self.assertRaisesRegex(SourceScanError, "not supported"):
                SourceScanner().scan(root)

    def test_rejects_index_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_json(
                root / "model.safetensors.index.json",
                {"weight_map": {"a": "../outside.safetensors"}},
            )
            with self.assertRaisesRegex(
                SourceScanError,
                "normalized relative path",
            ):
                SourceScanner().scan(root)

    def test_rejects_invalid_auto_map(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root, auto_map="modeling_qwen3.Qwen3Model")
            _write_safetensors(
                root / "model.safetensors",
                {"a": ("F32", (1,))},
            )
            with self.assertRaisesRegex(SourceScanError, "auto_map"):
                SourceScanner().scan(root)

    def test_remote_model_code_is_not_imported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(
                root,
                auto_map={"AutoModelForCausalLM": "modeling_qwen3.Qwen3Model"},
            )
            (root / "modeling_qwen3.py").write_text(
                "raise RuntimeError('must not import')\n",
                encoding="utf-8",
            )
            _write_safetensors(
                root / "model.safetensors",
                {"a": ("F32", (1,))},
            )
            metadata = SourceScanner().scan(root).metadata
            self.assertTrue(metadata.has_remote_code)

    def test_rejects_missing_shard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_json(
                root / "model.safetensors.index.json",
                {"weight_map": {"a": "missing.safetensors"}},
            )
            with self.assertRaisesRegex(SourceScanError, "is missing"):
                SourceScanner().scan(root)

    def test_rejects_index_shard_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_safetensors(
                root / "model-00001-of-00001.safetensors",
                {
                    "a": ("F32", (1,)),
                    "extra": ("F32", (1,)),
                },
            )
            _write_json(
                root / "model.safetensors.index.json",
                {"weight_map": {"a": "model-00001-of-00001.safetensors"}},
            )
            with self.assertRaisesRegex(SourceScanError, "unindexed tensors"):
                SourceScanner().scan(root)

    def test_rejects_unreferenced_weight_file_with_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            size = _write_safetensors(
                root / "model-00001-of-00001.safetensors",
                {"a": ("F32", (1,))},
            )
            _write_safetensors(
                root / "adapter_model.safetensors",
                {"adapter": ("F32", (1,))},
            )
            _write_json(
                root / "model.safetensors.index.json",
                {
                    "metadata": {"total_size": size},
                    "weight_map": {"a": "model-00001-of-00001.safetensors"},
                },
            )
            with self.assertRaisesRegex(
                SourceScanError,
                "unreferenced safetensors",
            ):
                SourceScanner().scan(root)

    def test_rejects_nested_unreferenced_weight_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            size = _write_safetensors(
                root / "weights" / "model.safetensors",
                {"a": ("F32", (1,))},
            )
            _write_safetensors(
                root / "weights" / "old.safetensors",
                {"old": ("F32", (1,))},
            )
            _write_json(
                root / "model.safetensors.index.json",
                {
                    "metadata": {"total_size": size},
                    "weight_map": {"a": "weights/model.safetensors"},
                },
            )
            with self.assertRaisesRegex(
                SourceScanError,
                "unreferenced safetensors",
            ):
                SourceScanner().scan(root)

    def test_rejects_incorrect_index_total_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_safetensors(
                root / "model-00001-of-00001.safetensors",
                {"a": ("F32", (1,))},
            )
            _write_json(
                root / "model.safetensors.index.json",
                {
                    "metadata": {"total_size": 100},
                    "weight_map": {"a": "model-00001-of-00001.safetensors"},
                },
            )
            with self.assertRaisesRegex(SourceScanError, "tensor data"):
                SourceScanner().scan(root)

    def test_inspect_command_outputs_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_config(root)
            _write_safetensors(
                root / "model.safetensors",
                {"a": ("F32", (2,))},
            )
            output = io.StringIO()
            with redirect_stdout(output):
                convert_main(["inspect", "--model", str(root)])
            document = json.loads(output.getvalue())
            self.assertEqual(document["model_type"], "qwen3")
            self.assertEqual(document["tensor_count"], 1)
            self.assertEqual(document["dtypes"], ["F32"])

    def test_rejects_external_weight_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "model"
            root.mkdir()
            _write_config(root)
            target = base / "outside.safetensors"
            _write_safetensors(target, {"a": ("F32", (1,))})
            try:
                (root / "model.safetensors").symlink_to(target)
            except OSError as error:
                self.skipTest(f"symbolic links unavailable: {error}")
            with self.assertRaisesRegex(SourceScanError, "escapes"):
                SourceScanner().scan(root)

    def test_path_policy_rejects_outside_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "model"
            root.mkdir()
            outside = base / "outside.safetensors"
            outside.write_bytes(b"outside")
            with self.assertRaisesRegex(SourceScanError, "escapes"):
                SourceScanner()._validate_source_path(
                    root,
                    outside,
                    "outside",
                )

    def test_allows_hugging_face_cache_blob_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "models--org--model"
            blobs = cache / "blobs"
            snapshot = cache / "snapshots" / "revision"
            blobs.mkdir(parents=True)
            snapshot.mkdir(parents=True)
            config_blob = blobs / "config-hash"
            tokenizer_blob = blobs / "tokenizer-hash"
            weight_blob = blobs / "weight-hash"
            _write_json(
                config_blob,
                {
                    "architectures": ["Qwen3ForCausalLM"],
                    "model_type": "qwen3",
                },
            )
            _write_safetensors(
                weight_blob,
                {"a": ("F32", (1,))},
            )
            _write_json(tokenizer_blob, {"version": "1.0"})
            try:
                (snapshot / "config.json").symlink_to(config_blob)
                (snapshot / "model.safetensors").symlink_to(weight_blob)
                (snapshot / "tokenizer.json").symlink_to(tokenizer_blob)
            except OSError as error:
                self.skipTest(f"symbolic links unavailable: {error}")
            metadata = SourceScanner().scan(snapshot).metadata
            self.assertEqual(tuple(metadata.tensors), ("a",))
            self.assertEqual(
                metadata.tokenizer_file_fingerprints["tokenizer.json"].resolved_path,
                tokenizer_blob.resolve(),
            )

    def test_path_policy_allows_hugging_face_cache_blob(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "models--org--model"
            blob = cache / "blobs" / "weight-hash"
            snapshot = cache / "snapshots" / "revision"
            blob.parent.mkdir(parents=True)
            snapshot.mkdir(parents=True)
            blob.write_bytes(b"weight")
            SourceScanner()._validate_source_path(
                snapshot,
                blob,
                "model.safetensors",
            )

    def test_rejects_hugging_face_cache_with_symlinked_blobs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cache = base / "models--org--model"
            snapshot = cache / "snapshots" / "revision"
            outside = base / "outside"
            snapshot.mkdir(parents=True)
            outside.mkdir()
            _write_config(snapshot)
            target = outside / "weight-hash"
            _write_safetensors(target, {"a": ("F32", (1,))})
            try:
                (cache / "blobs").symlink_to(
                    outside,
                    target_is_directory=True,
                )
                (snapshot / "model.safetensors").symlink_to(target)
            except OSError as error:
                self.skipTest(f"symbolic links unavailable: {error}")
            with self.assertRaisesRegex(SourceScanError, "escapes"):
                SourceScanner().scan(snapshot)


if __name__ == "__main__":
    unittest.main()
