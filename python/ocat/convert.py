"""Offline Hugging Face checkpoint to ocat artifact converter."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ocat.converter.source import SourceScanError, SourceScanner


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
        help="Hugging Face model id or local path",
    )
    build_parser.add_argument(
        "--out",
        required=True,
        help="output artifact directory",
    )
    build_parser.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "f16"],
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

    raise NotImplementedError(f"ocat-convert build: not implemented; args={args}")


if __name__ == "__main__":
    main()
