"""Offline Hugging Face checkpoint to ocat artifact converter."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ocat.converter.artifact import build_artifact, parse_size
from ocat.converter.errors import ConversionError
from ocat.converter.source import SourceScanError, SourceScanner
from ocat.converter.validator import validate_artifact


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocat-convert", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser(
        "inspect",
        help="inspect a local Hugging Face model directory",
    )
    inspect_parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="local Hugging Face model directory",
    )

    build_parser = commands.add_parser(
        "build",
        help="build an ocat artifact",
    )
    build_parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="local Hugging Face model directory",
    )
    build_parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="output artifact directory",
    )
    build_parser.add_argument(
        "--max-shard-size",
        default=parse_size("1GiB"),
        type=parse_size,
        help="maximum tensor payload bytes per shard, such as 1GiB",
    )
    build_parser.add_argument(
        "--chunk-size",
        default=parse_size("8MiB"),
        type=parse_size,
        help="streaming copy size, such as 8MiB",
    )

    validate_parser = commands.add_parser(
        "validate",
        help="validate an ocat artifact without loading CUDA",
    )
    validate_parser.add_argument(
        "--artifact",
        required=True,
        type=Path,
        help="local ocat artifact directory",
    )
    return parser


def _inspect(model_directory: Path) -> dict[str, object]:
    model = SourceScanner().scan(model_directory)
    metadata = model.metadata
    return {
        "architectures": list(metadata.architectures),
        "dtypes": list(metadata.dtype_counts),
        "has_generation_config": metadata.generation_config is not None,
        "has_remote_code": metadata.has_remote_code,
        "model_type": metadata.model_type,
        "tensor_count": len(metadata.tensors),
        "tokenizer_files": list(metadata.tokenizer_files),
        "total_tensor_bytes": metadata.total_tensor_bytes,
        "total_weight_file_bytes": metadata.total_weight_file_bytes,
        "weight_file_count": len(metadata.weight_files),
        "weight_index_file": metadata.weight_index_file,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        try:
            document = _inspect(args.model)
        except SourceScanError as error:
            parser.error(str(error))
        sys.stdout.write(
            json.dumps(
                document,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        return

    if args.command == "build":
        try:
            manifest = build_artifact(
                args.model,
                args.out,
                max_shard_size=args.max_shard_size,
                chunk_size=args.chunk_size,
            )
        except (SourceScanError, ConversionError) as error:
            parser.error(str(error))
        _write_document(
            {
                "artifact": str(args.out),
                "file_count": len(manifest.files) + 1,
                "weight_files": list(manifest.weight_files),
            }
        )
        return

    if args.command == "validate":
        try:
            artifact = validate_artifact(args.artifact)
        except ConversionError as error:
            parser.error(str(error))
        _write_document(
            {
                "artifact": str(artifact.root),
                "model_type": artifact.manifest.source.model_type,
                "tensor_count": len(artifact.tensor_index.tensors),
                "weight_files": list(artifact.manifest.weight_files),
            }
        )
        return

    raise AssertionError(f"unhandled command {args.command!r}")


def _write_document(document: dict[str, object]) -> None:
    sys.stdout.write(
        json.dumps(
            document,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
