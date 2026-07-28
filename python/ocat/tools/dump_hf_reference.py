"""Dump eager FP32 Hugging Face logits and hidden states to an NPZ file."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _prompt_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        records.append(value)
    if not records:
        raise ValueError(f"{path}: no prompts found")
    return records


def _record_name(record: dict[str, Any], index: int) -> str:
    raw = str(record.get("name", f"prompt_{index}"))
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    if not name:
        raise ValueError(f"prompt {index}: invalid name")
    return name


def main() -> None:
    parser = argparse.ArgumentParser(prog="ocat-dump-ref", description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--revision")
    args = parser.parse_args()

    if args.decode_steps < 0:
        parser.error("--decode-steps must not be negative")
    try:
        import numpy as np
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "ocat-dump-ref requires NumPy, PyTorch, and Transformers"
        ) from error

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=False,
    ).to(args.device)
    model.eval()
    tokenizer = None
    arrays: dict[str, Any] = {}
    for index, record in enumerate(_prompt_records(Path(args.prompt_file))):
        name = _record_name(record, index)
        if "input_ids" in record:
            input_ids = record["input_ids"]
            if (
                not isinstance(input_ids, list)
                or not input_ids
                or any(
                    isinstance(token, bool) or not isinstance(token, int)
                    for token in input_ids
                )
            ):
                raise ValueError(f"{name}: input_ids must be a non-empty int list")
        elif isinstance(record.get("text"), str):
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(
                    args.model,
                    revision=args.revision,
                    trust_remote_code=False,
                )
            input_ids = tokenizer.encode(record["text"], add_special_tokens=False)
        else:
            raise ValueError(f"{name}: expected input_ids or text")

        sequence = list(input_ids)
        forced_ids = record.get("forced_ids")
        if forced_ids is not None and (
            not isinstance(forced_ids, list)
            or any(
                isinstance(token, bool) or not isinstance(token, int)
                for token in forced_ids
            )
        ):
            raise ValueError(f"{name}: forced_ids must be an int list")
        decode_tokens = list(forced_ids) if forced_ids is not None else None

        with torch.inference_mode():
            inputs = torch.tensor([sequence], dtype=torch.long, device=args.device)
            output = model(
                input_ids=inputs,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            arrays[f"{name}.prefill_logits"] = output.logits[0].float().cpu().numpy()
            for layer, hidden in enumerate(output.hidden_states):
                arrays[f"{name}.hidden_{layer}"] = hidden[0].float().cpu().numpy()

            decode_logits: list[Any] = []
            steps = (
                len(decode_tokens) if decode_tokens is not None else args.decode_steps
            )
            for step in range(steps):
                next_token = (
                    decode_tokens[step]
                    if decode_tokens is not None
                    else int(torch.argmax(output.logits[0, -1]).item())
                )
                sequence.append(next_token)
                inputs = torch.tensor([sequence], dtype=torch.long, device=args.device)
                output = model(
                    input_ids=inputs,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                decode_logits.append(output.logits[0, -1].float().cpu().numpy())
            arrays[f"{name}.decode_logits"] = np.asarray(
                decode_logits, dtype=np.float32
            )
            arrays[f"{name}.input_ids"] = np.asarray(sequence, dtype=np.int64)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **arrays)


if __name__ == "__main__":
    main()
